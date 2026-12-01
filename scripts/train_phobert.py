import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
import yaml
from tqdm import tqdm

from scripts.analyze_oov import compute_oov_metrics, parse_prediction_file
from src.data_loader.conll_dataset import build_vocabs, read_conll
from src.data_loader.token_alignment import (
    TransformerNERDataset,
    make_transformer_loader,
)
from src.evaluation.metrics import compute_span_metrics
from src.models.pretrained.transformer_ner import TransformerNER


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def build_linear_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
) -> LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step)
            / float(max(1, num_training_steps - num_warmup_steps)),
        )

    return LambdaLR(optimizer, lr_lambda)


def build_optimizer(
    model: TransformerNER,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> AdamW:
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    backbone_decay = []
    backbone_no_decay = []
    head_decay = []
    head_no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = any(nd in name for nd in no_decay)
        if name.startswith("backbone."):
            if is_no_decay:
                backbone_no_decay.append(param)
            else:
                backbone_decay.append(param)
        else:
            if is_no_decay:
                head_no_decay.append(param)
            else:
                head_decay.append(param)

    param_groups = []
    if backbone_decay:
        param_groups.append(
            {"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay}
        )
    if backbone_no_decay:
        param_groups.append(
            {"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0}
        )
    if head_decay:
        param_groups.append(
            {"params": head_decay, "lr": head_lr, "weight_decay": weight_decay}
        )
    if head_no_decay:
        param_groups.append(
            {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0}
        )

    return AdamW(param_groups, lr=backbone_lr)


@torch.no_grad()
def evaluate(
    model: TransformerNER,
    loader: Any,
    id_to_tag: Dict[int, str],
    device: torch.device,
) -> Tuple[Dict[str, Any], List[List[str]], List[List[str]], float]:
    model.eval()
    y_true: List[List[str]] = []
    y_pred: List[List[str]] = []
    n_sents = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        preds = model.predict(batch)
        n_sents += len(preds)
        for b, p in enumerate(preds):
            n = len(p)
            y_true.append([id_to_tag[int(i)] for i in batch["tags"][b, :n].tolist()])
            y_pred.append([id_to_tag[int(i)] for i in p])

    if device.type == "cuda":
        torch.cuda.synchronize()
    avg_latency_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_sents)
    metrics = compute_span_metrics(y_true, y_pred, digits=4)
    return metrics, y_true, y_pred, avg_latency_ms


def main(
    cfg_path: str,
    seed: Optional[int] = None,
    out_dir: Optional[str] = None,
    epochs: Optional[int] = None,
    use_crf: Optional[bool] = None,
    freeze_backbone: Optional[bool] = None,
    use_wandb: Optional[bool] = None,
    tokenizer: Any | None = None,
    backbone: Any | None = None,
) -> Dict[str, Any]:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if seed is not None:
        cfg["train"]["seed"] = int(seed)
    if out_dir is not None:
        cfg["train"]["out_dir"] = str(out_dir)
    if epochs is not None:
        cfg["train"]["epochs"] = int(epochs)
    if use_crf is not None:
        cfg["model"]["use_crf"] = bool(use_crf)
    if freeze_backbone is not None:
        cfg["model"]["freeze_backbone"] = bool(freeze_backbone)
    if use_wandb is not None:
        cfg["train"]["use_wandb"] = bool(use_wandb)

    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    d = cfg["data"]
    train, dev, test = (read_conll(d[k]) for k in ("train", "dev", "test"))
    print(f"Loaded datasets: train={len(train)}, dev={len(dev)}, test={len(test)} sentences")

    _, _, tag2id, id2tag = build_vocabs(train, lower_words=d.get("lower_words", False))
    print(f"Num tags: {len(tag2id)} ({list(tag2id.keys())})")

    m = cfg["model"]
    model_name = m.get("name", "vinai/phobert-base-v2")

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=m.get("use_fast_tokenizer", False),
        )

    pad_token_id = getattr(tokenizer, "pad_token_id", 1)
    if pad_token_id is None:
        pad_token_id = 1
    pad_tag_id = tag2id.get("O", 0)
    max_seq_len = int(d.get("max_seq_len", 256))
    lower_words = bool(d.get("lower_words", False))

    def make_dl(sents, shuffle):
        ds = TransformerNERDataset(
            sents=sents,
            tokenizer=tokenizer,
            tag_to_id=tag2id,
            max_seq_len=max_seq_len,
            lower_words=lower_words,
        )
        return ds, make_transformer_loader(
            ds,
            batch_size=int(cfg["train"]["batch_size"]),
            shuffle=shuffle,
            pad_token_id=int(pad_token_id),
            pad_tag_id=int(pad_tag_id),
        )

    _, tr_loader = make_dl(train, True)
    _, dv_loader = make_dl(dev, False)
    te_ds, te_loader = make_dl(test, False)

    model = TransformerNER(
        num_tags=len(tag2id),
        model_name=model_name,
        backbone=backbone,
        hidden_size=m.get("hidden_size", None),
        dropout=float(m.get("dropout", 0.1)),
        use_crf=bool(m.get("use_crf", False)),
        constrain_bio=bool(m.get("constrain_bio", False)),
        id_to_tag=id2tag,
        freeze_backbone=bool(m.get("freeze_backbone", False)),
        pretrained=bool(m.get("pretrained", True)),
    ).to(device)

    t_cfg = cfg["train"]
    backbone_lr = float(t_cfg.get("lr", 3e-5))
    head_lr = float(t_cfg.get("head_lr", max(backbone_lr * 10.0, 1e-4)))
    weight_decay = float(t_cfg.get("weight_decay", 0.01))
    grad_accum = max(1, int(t_cfg.get("grad_accum_steps", 1)))
    num_epochs = int(t_cfg["epochs"])

    opt = build_optimizer(model, backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(len(tr_loader) / grad_accum))
    total_steps = max(1, steps_per_epoch * num_epochs)
    warmup_steps = int(total_steps * float(t_cfg.get("warmup_ratio", 0.1)))
    scheduler = build_linear_warmup_scheduler(opt, warmup_steps, total_steps)

    wb_run = None
    if t_cfg.get("use_wandb", False):
        try:
            import wandb

            wb_run = wandb.init(
                project=t_cfg.get("wandb_project", "vietnamese-ner"),
                name=t_cfg.get("wandb_run_name", Path(t_cfg["out_dir"]).name),
                config=cfg,
            )
        except Exception as exc:
            print(f"W&B disabled: {exc}")

    out = Path(t_cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    best_f1, bad_epochs = -1.0, 0
    history: List[Dict[str, Any]] = []

    print(f"--- Training {model_name} (use_crf={model.use_crf}, freeze={model.freeze_backbone}) ---")
    for ep in range(1, num_epochs + 1):
        model.train()
        tot_loss = 0.0
        opt.zero_grad()

        for step, batch in enumerate(tqdm(tr_loader, desc=f"Epoch {ep:02d}", leave=False), start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model.loss(batch)
            scaled_loss = loss / grad_accum
            scaled_loss.backward()
            tot_loss += loss.item()

            if step % grad_accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.get("clip", 1.0)))
                opt.step()
                scheduler.step()
                opt.zero_grad()

        dev_metrics, _, _, _ = evaluate(model, dv_loader, id2tag, device)
        dev_f1 = dev_metrics["f1"]
        avg_loss = tot_loss / max(1, len(tr_loader))
        cur_lr = float(scheduler.get_last_lr()[0]) if scheduler.get_last_lr() else backbone_lr

        record = {
            "epoch": ep,
            "train_loss": float(avg_loss),
            "dev_precision": float(dev_metrics["precision"]),
            "dev_recall": float(dev_metrics["recall"]),
            "dev_f1": float(dev_f1),
            "dev_macro_f1": float(dev_metrics["macro_f1"]),
            "lr": cur_lr,
        }
        history.append(record)
        print(
            f"Epoch {ep:02d} | Train Loss: {avg_loss:.4f} | "
            f"Dev F1: {dev_f1:.4f} | Dev Macro F1: {dev_metrics['macro_f1']:.4f}"
        )

        if wb_run is not None:
            wb_run.log(record)

        if dev_f1 > best_f1:
            best_f1 = dev_f1
            bad_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "tag_to_id": dict(tag2id),
                    "id_to_tag": {int(k): str(v) for k, v in id2tag.items()},
                },
                out / "best.pt",
            )
            print(f"  -> Saved new best checkpoint (Dev F1 = {best_f1:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= int(t_cfg.get("patience", 5)):
                print(f"Early stopping after {ep} epochs.")
                break

    print("--- Evaluating on Test set with best checkpoint ---")
    ckpt = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    test_metrics, y_true, y_pred, avg_latency_ms = evaluate(model, te_loader, id2tag, device)
    print(
        f"Final Results: Best Dev F1 = {best_f1:.4f} | "
        f"Test P = {test_metrics['precision']:.4f} | "
        f"Test R = {test_metrics['recall']:.4f} | "
        f"Test F1 (Strict) = {test_metrics['f1']:.4f} | "
        f"Test Macro F1 = {test_metrics['macro_f1']:.4f} | "
        f"Latency = {avg_latency_ms:.3f} ms/sent"
    )
    print("\nClassification Report:")
    print(test_metrics["report"])

    pred_path = out / "test_pred.tsv"
    with open(pred_path, "w", encoding="utf-8") as f:
        for sample, t_tags, p_tags in zip(te_ds.samples, y_true, y_pred):
            for tok, true_t, pred_t in zip(sample["tokens"], t_tags, p_tags):
                f.write(f"{tok}\t{true_t}\t{pred_t}\n")
            f.write("\n")
    print(f"Saved test predictions to: {pred_path}")

    train_vocab = {tok.lower() for toks, _ in train for tok in toks}
    oov_res = compute_oov_metrics(parse_prediction_file(pred_path), train_vocab, lower=True)
    in_vocab_f1 = float(oov_res["in_vocab"]["f1"])
    oov_f1 = float(oov_res["oov"]["f1"])

    metrics_payload = {
        "best_dev_f1": float(best_f1),
        "test_precision": float(test_metrics["precision"]),
        "test_recall": float(test_metrics["recall"]),
        "test_f1": float(test_metrics["f1"]),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "in_vocab_f1": in_vocab_f1,
        "oov_f1": oov_f1,
        "per_entity": test_metrics["per_entity"],
        "avg_latency_ms": float(avg_latency_ms),
        "history": history,
        "cfg": cfg,
    }
    metrics_path = out / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)
    print(f"Saved metrics to: {metrics_path}")

    if wb_run is not None:
        wb_run.summary["best_dev_f1"] = float(best_f1)
        wb_run.summary["precision"] = float(test_metrics["precision"])
        wb_run.summary["recall"] = float(test_metrics["recall"])
        wb_run.summary["f1"] = float(test_metrics["f1"])
        wb_run.summary["macro_f1"] = float(test_metrics["macro_f1"])
        wb_run.summary["in_vocab_f1"] = in_vocab_f1
        wb_run.summary["oov_f1"] = oov_f1
        wb_run.summary["avg_latency_ms"] = float(avg_latency_ms)
        per_entity_rows = [
            [
                ent,
                float(vals["precision"]),
                float(vals["recall"]),
                float(vals["f1"]),
                int(vals["support"]),
            ]
            for ent, vals in sorted(test_metrics.get("per_entity", {}).items())
        ]
        if per_entity_rows:
            wb_run.log(
                {
                    "per_entity_metrics": wandb.Table(
                        columns=["entity", "precision", "recall", "f1", "support"],
                        data=per_entity_rows,
                    )
                }
            )
        wb_run.finish()

    return metrics_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phobert.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--use_crf",
        type=lambda x: str(x).lower() in ("true", "1", "yes"),
        default=None,
    )
    parser.add_argument(
        "--freeze_backbone",
        type=lambda x: str(x).lower() in ("true", "1", "yes"),
        default=None,
    )
    parser.add_argument("--use_wandb", action="store_true", default=None)
    args = parser.parse_args()
    main(
        args.config,
        seed=args.seed,
        out_dir=args.out_dir,
        epochs=args.epochs,
        use_crf=args.use_crf,
        freeze_backbone=args.freeze_backbone,
        use_wandb=args.use_wandb,
    )
