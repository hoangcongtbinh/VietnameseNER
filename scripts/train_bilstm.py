import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Optional

# Đảm bảo root project nằm trong sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import yaml
from tqdm import tqdm

from scripts.analyze_oov import compute_oov_metrics, parse_prediction_file
from src.data_loader.augmentation import (
    ORTH_FEAT_DIM,
    augment_contextual_entity_replacement,
    oversample_rare_sentences,
)
from src.data_loader.conll_dataset import (
    NERDataset,
    build_vocabs,
    make_loader,
    read_conll,
)
from src.data_loader.embeddings import build_embedding_matrix, load_pretrained
from src.evaluation.metrics import compute_span_metrics
from src.evaluation.wandb_logger import (
    build_run_metadata,
    collect_hardware_info,
    compute_dataset_stats,
    count_model_params,
    format_epoch_metrics,
    infer_data_level,
    init_wandb_run,
    log_final_evaluation,
)
from src.llm_experiments.error_analysis import (
    analyze_span_errors,
    build_sentence_error_records,
    compute_token_confusion_matrix,
)
from src.models.bilstm_crf.model import BiLSTMCRF


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, loader, id_to_tag, device, logit_bias: Optional[torch.Tensor] = None):
    model.eval()
    y_true, y_pred = [], []
    n_sents = 0
    tot_loss = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        tot_loss += float(model.loss(batch).item())
        preds = model.predict(batch, logit_bias=logit_bias)
        n_sents += len(preds)
        for b, p in enumerate(preds):
            n = len(p)
            y_true.append([id_to_tag[i] for i in batch["tags"][b, :n].tolist()])
            y_pred.append([id_to_tag[i] for i in p])
    if device.type == "cuda":
        torch.cuda.synchronize()
    avg_latency_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_sents)
    metrics = compute_span_metrics(y_true, y_pred, digits=4)
    metrics["val_loss"] = float(tot_loss / max(1, len(loader)))
    return metrics, y_true, y_pred, avg_latency_ms


def tune_job_logit_bias(
    model,
    dev_loader,
    tag_to_id,
    id_to_tag,
    device,
    grid=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    max_micro_drop: float = 0.001,
):
    """Tìm hệ số cộng thêm delta_b cho B-JOB/I-JOB trên tập Dev (không làm tụt Micro F1 > max_micro_drop)."""
    job_ids = [tag_to_id[t] for t in ("B-JOB", "I-JOB") if t in tag_to_id]
    if not job_ids:
        return None, 0.0, []
    base_metrics, _, _, _ = evaluate(model, dev_loader, id_to_tag, device, logit_bias=None)
    base_micro = float(base_metrics["f1"])
    best_delta = 0.0
    best_macro = float(base_metrics["macro_f1"])
    best_bias: Optional[torch.Tensor] = None
    search_log = []
    for delta in grid:
        bias = torch.zeros(len(tag_to_id), dtype=torch.float32, device=device)
        for jid in job_ids:
            bias[jid] = float(delta)
        m, _, _, _ = evaluate(model, dev_loader, id_to_tag, device, logit_bias=bias if delta != 0.0 else None)
        job_f1 = float(m["per_entity"].get("JOB", {}).get("f1", 0.0))
        rec = {
            "delta_b": float(delta),
            "dev_f1": float(m["f1"]),
            "dev_macro_f1": float(m["macro_f1"]),
            "dev_job_f1": job_f1,
        }
        search_log.append(rec)
        if m["f1"] >= base_micro - max_micro_drop and m["macro_f1"] > best_macro:
            best_macro = float(m["macro_f1"])
            best_delta = float(delta)
            best_bias = bias if delta != 0.0 else None
    return best_bias, best_delta, search_log


def main(
    cfg_path: str,
    seed: Optional[int] = None,
    out_dir: Optional[str] = None,
    epochs: Optional[int] = None,
    use_wandb: Optional[bool] = None,
    wandb_entity: Optional[str] = None,
    wandb_group: Optional[str] = None,
    wandb_run_name: Optional[str] = None,
    wandb_tags: Optional[List[str]] = None,
    resume: bool = False,
):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if seed is not None:
        cfg["train"]["seed"] = int(seed)
    if out_dir is not None:
        cfg["train"]["out_dir"] = str(out_dir)
    if epochs is not None:
        cfg["train"]["epochs"] = int(epochs)
    if use_wandb is not None:
        cfg["train"]["use_wandb"] = bool(use_wandb)
    if wandb_entity is not None:
        cfg["train"]["wandb_entity"] = str(wandb_entity)
    if wandb_group is not None:
        cfg["train"]["wandb_group"] = str(wandb_group)
    if wandb_run_name is not None:
        cfg["train"]["wandb_run_name"] = str(wandb_run_name)
    if wandb_tags is not None:
        cfg["train"]["wandb_tags"] = [str(t) for t in wandb_tags if t]

    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hardware = collect_hardware_info(device)
    print(f"Using device: {device} ({hardware['gpu_name']})")

    d = cfg["data"]
    data_level = infer_data_level(d)
    d["level"] = data_level
    train, dev, test = (read_conll(d[k]) for k in ("train", "dev", "test"))
    orig_train = list(train)
    aug_mode = d.get("augmentation")
    if aug_mode:
        aug_factor = int(d.get("aug_factor", 2))
        aug_tags = tuple(d.get("aug_tags", ["JOB", "TRANSPORTATION", "NAME"]))
        if aug_mode == "oversample":
            train = oversample_rare_sentences(train, rare_tags=aug_tags, factor=aug_factor, seed=cfg["train"]["seed"])
        elif aug_mode == "entity_replacement":
            train = augment_contextual_entity_replacement(
                train, target_tags=aug_tags, factor=aug_factor, seed=cfg["train"]["seed"]
            )
        else:
            raise ValueError(f"Unsupported data.augmentation: {aug_mode}")
        print(f"Applied augmentation '{aug_mode}' (factor={aug_factor}): {len(orig_train)} -> {len(train)} train sents")
    print(f"Loaded datasets ({data_level}): train={len(train)}, dev={len(dev)}, test={len(test)} sentences")

    wv, cv, tag2id, id2tag = build_vocabs(train, lower_words=d["lower_words"])
    print(f"Vocab sizes: word={len(wv)}, char={len(cv)}, tags={len(tag2id)} ({list(tag2id.keys())})")

    e = cfg["embedding"]
    embedding_coverage: Optional[float] = None
    if e.get("path"):
        print(f"Loading pretrained embeddings from {e['path']}...")
        vocab_filter = {tok for tok in wv.stoi} | {tok.lower() for tok in wv.stoi}
        kv = load_pretrained(e["path"], e.get("binary", False), filter_vocab=vocab_filter)
        emb, stats = build_embedding_matrix(wv, kv, e["dim"], seed=cfg["train"]["seed"])
        embedding_coverage = float(stats["coverage"])
        print(f"Embedding coverage: {stats['found']}/{stats['vocab']} ({embedding_coverage*100:.2f}%)")
    else:
        emb, _ = build_embedding_matrix(wv, None, e["dim"], seed=cfg["train"]["seed"])

    m = cfg["model"]
    use_orth_feats = bool(m.get("use_orth_feats", False))

    def make_dl(sents, shuffle):
        ds = NERDataset(
            sents, wv, cv, tag2id, d["lower_words"], d["max_word_len"], use_orth_feats=use_orth_feats
        )
        return make_loader(ds, cfg["train"]["batch_size"], shuffle)

    tr_loader = make_dl(train, True)
    dv_loader = make_dl(dev, False)
    te_loader = make_dl(test, False)

    model = BiLSTMCRF(
        vocab_size=len(wv),
        num_tags=len(tag2id),
        n_chars=len(cv),
        word_dim=e["dim"],
        emb_matrix=emb,
        freeze_emb=e.get("freeze", False),
        char_dim=m.get("char_dim", 30),
        char_filters=m.get("char_filters", 50),
        char_kernel_sizes=m.get("char_kernel_sizes"),
        use_char=m.get("use_char", True),
        char_encoder_type=m.get("char_encoder_type", "cnn"),
        char_dropout=m.get("char_dropout", 0.5),
        orth_dim=ORTH_FEAT_DIM if use_orth_feats else 0,
        hidden=m.get("hidden", 256),
        num_layers=m.get("num_layers", 2),
        dropout=m.get("dropout", 0.33),
        word_dropout=m.get("word_dropout", 0.05),
        use_crf=m.get("use_crf", True),
        constrain_bio=m.get("constrain_bio", False),
        id_to_tag=id2tag,
    ).to(device)

    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["train"]["lr"],
    )

    out = Path(cfg["train"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    param_counts = count_model_params(model)
    print(
        f"Model params: total={param_counts['num_params']:,} | "
        f"trainable={param_counts['trainable_params']:,}"
    )

    char_tag = f"char:{m.get('char_encoder_type', 'cnn')}" if m.get("use_char", True) else "char:none"
    crf_tag = "crf:on" if m.get("use_crf", True) else "crf:off"
    extra_tags = [char_tag, crf_tag, *(cfg["train"].get("wandb_tags") or [])]
    default_group, run_tags = build_run_metadata(
        model_family="bilstm-crf",
        level=data_level,
        seed=cfg["train"]["seed"],
        extra_tags=extra_tags,
    )

    dataset_stats = compute_dataset_stats(train, dev, test)
    wb_run = None
    if cfg["train"].get("use_wandb", False):
        wb_config = {
            **cfg,
            "model_family": "bilstm-crf",
            "optimizer": "Adam",
            "scheduler": "none",
            "hardware": hardware,
            "model_stats": param_counts,
            "data_stats": {
                "level": data_level,
                "train_sents": len(train),
                "dev_sents": len(dev),
                "test_sents": len(test),
                "word_vocab_size": len(wv),
                "char_vocab_size": len(cv),
                "num_tags": len(tag2id),
                "embedding_coverage": embedding_coverage,
                "splits": dataset_stats,
            },
        }
        wb_run = init_wandb_run(
            project=cfg["train"].get("wandb_project", "vietnamese-ner"),
            entity=cfg["train"].get("wandb_entity"),
            name=cfg["train"].get("wandb_run_name", out.name),
            group=cfg["train"].get("wandb_group", default_group),
            job_type="train",
            tags=run_tags,
            config=wb_config,
        )

    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    history = []
    start_epoch = 1
    prior_train_time_sec = 0.0

    latest_ckpt_path = out / "latest.pt"
    if resume and latest_ckpt_path.exists():
        print(f"--- Resume BiLSTM-CRF từ checkpoint: {latest_ckpt_path} ---")
        res_ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(res_ckpt["model"])
        if "optimizer" in res_ckpt:
            opt.load_state_dict(res_ckpt["optimizer"])
        start_epoch = int(res_ckpt.get("epoch", 0)) + 1
        best_f1 = float(res_ckpt.get("best_f1", res_ckpt.get("dev_f1", -1.0)))
        best_epoch = int(res_ckpt.get("best_epoch", res_ckpt.get("epoch", 0)))
        bad_epochs = int(res_ckpt.get("bad_epochs", 0))
        history = list(res_ckpt.get("history", []))
        prior_train_time_sec = float(res_ckpt.get("elapsed_train_time_sec", 0.0))
        print(
            f"  -> Tiếp tục từ epoch {start_epoch}/{cfg['train']['epochs']} "
            f"(best_f1={best_f1:.4f} tại epoch {best_epoch}, bad_epochs={bad_epochs})"
        )

    train_t0 = time.perf_counter()

    print("--- Bắt đầu huấn luyện BiLSTM-CRF ---")
    for ep in range(start_epoch, cfg["train"]["epochs"] + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tot_loss = 0.0
        for batch in tqdm(tr_loader, desc=f"Epoch {ep:02d}", leave=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            loss = model.loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["clip"])
            opt.step()
            tot_loss += loss.item()

        dev_metrics, _, _, _ = evaluate(model, dv_loader, id2tag, device)
        dev_f1 = dev_metrics["f1"]
        avg_loss = tot_loss / max(1, len(tr_loader))
        epoch_time_sec = time.perf_counter() - ep_t0
        cur_lr = float(opt.param_groups[0]["lr"])
        record = {
            "epoch": ep,
            "train_loss": avg_loss,
            "val_loss": float(dev_metrics.get("val_loss", 0.0)),
            "dev_precision": float(dev_metrics["precision"]),
            "dev_recall": float(dev_metrics["recall"]),
            "dev_f1": dev_f1,
            "dev_macro_f1": float(dev_metrics["macro_f1"]),
            "lr": cur_lr,
            "epoch_time_sec": float(epoch_time_sec),
        }
        history.append(record)
        print(
            f"Epoch {ep:02d} | Train Loss: {avg_loss:.4f} | "
            f"Dev F1: {dev_f1:.4f} | Time: {epoch_time_sec:.1f}s"
        )
        if wb_run is not None:
            wb_run.log(format_epoch_metrics(record))

        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_epoch = ep
            bad_epochs = 0
            # Chỉ lưu pure Python primitives + tensors để weights_only=True hoạt động an toàn
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "word_vocab": list(wv.itos),
                    "char_vocab": list(cv.itos),
                    "tag_to_id": dict(tag2id),
                    "id_to_tag": {int(k): str(v) for k, v in id2tag.items()},
                },
                out / "best.pt",
            )
            print(f"  -> Lưu checkpoint mới tốt nhất (Dev F1 = {best_f1:.4f})")
        else:
            bad_epochs += 1

        # Lưu trạng thái đầy đủ sau mỗi epoch để hỗ trợ --resume
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "epoch": ep,
                "train_loss": avg_loss,
                "dev_f1": dev_f1,
                "best_f1": best_f1,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
                "history": history,
                "elapsed_train_time_sec": prior_train_time_sec + (time.perf_counter() - train_t0),
                "cfg": cfg,
                "word_vocab": list(wv.itos),
                "char_vocab": list(cv.itos),
                "tag_to_id": dict(tag2id),
                "id_to_tag": {int(k): str(v) for k, v in id2tag.items()},
            },
            latest_ckpt_path,
        )

        if bad_epochs >= cfg["train"]["patience"]:
            print(f"Early stopping kích hoạt sau {ep} epochs (Dev F1 không cải thiện {bad_epochs} lần).")
            break

    train_time_sec = prior_train_time_sec + (time.perf_counter() - train_t0)

    # Đánh giá trên tập test bằng checkpoint tốt nhất
    print("--- Đánh giá trên tập Test bằng checkpoint tốt nhất ---")
    ckpt = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])

    decode_cfg = cfg.get("decode", {})
    logit_bias = None
    best_delta_b = 0.0
    bias_search_log = []
    if decode_cfg.get("tune_job_bias", False):
        grid = decode_cfg.get("job_bias_grid", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        max_drop = float(decode_cfg.get("max_micro_drop", 0.001))
        logit_bias, best_delta_b, bias_search_log = tune_job_logit_bias(
            model, dv_loader, tag2id, id2tag, device, grid=grid, max_micro_drop=max_drop
        )
        print(f"Logit Bias Tuning (Dev): best delta_b={best_delta_b:.2f} | log={bias_search_log}")
        if logit_bias is not None:
            ckpt["logit_bias"] = logit_bias.detach().cpu().tolist()
            torch.save(ckpt, out / "best.pt")

    test_metrics, y_true, y_pred, avg_latency_ms = evaluate(
        model, te_loader, id2tag, device, logit_bias=logit_bias
    )
    print(
        f"Kết quả cuối: Best Dev F1 = {best_f1:.4f} | "
        f"Test P = {test_metrics['precision']:.4f} | "
        f"Test R = {test_metrics['recall']:.4f} | "
        f"Test F1 (Strict) = {test_metrics['f1']:.4f} | "
        f"Latency = {avg_latency_ms:.3f} ms/sent"
    )
    print("\nBáo cáo phân loại chi tiết (Classification Report):")
    print(test_metrics["report"])

    # Lưu file dự đoán theo quy chuẩn nhóm: Token \t True \t Pred
    pred_path = out / "test_pred.tsv"
    with open(pred_path, "w", encoding="utf-8") as f:
        for (toks, _), t, p in zip(test, y_true, y_pred):
            for tok, true_t, pred_t in zip(toks, t, p):
                f.write(f"{tok}\t{true_t}\t{pred_t}\n")
            f.write("\n")
    print(f"Đã lưu kết quả dự đoán test tại: {pred_path}")

    pred_sents = parse_prediction_file(pred_path)
    train_vocab = {tok.lower() for toks, _ in orig_train for tok in toks}
    oov_res = compute_oov_metrics(pred_sents, train_vocab, lower=True)
    in_vocab_f1 = float(oov_res["in_vocab"]["f1"])
    oov_f1 = float(oov_res["oov"]["f1"])
    err_analysis = analyze_span_errors(pred_sents, max_examples_per_type=5)
    error_counts = err_analysis["counts"]
    error_examples = err_analysis["examples"]
    sentence_records = build_sentence_error_records(pred_sents)
    confusion_matrix = compute_token_confusion_matrix(pred_sents)

    sent_pred_path = out / "sentence_predictions.json"
    with open(sent_pred_path, "w", encoding="utf-8") as f:
        json.dump(sentence_records, f, ensure_ascii=False, indent=2)

    avg_epoch_time_sec = float(train_time_sec / max(1, len(history)))
    metrics_payload = {
        "best_dev_f1": float(best_f1),
        "best_epoch": int(best_epoch),
        "epochs_trained": len(history),
        "train_time_sec": float(train_time_sec),
        "avg_epoch_time_sec": avg_epoch_time_sec,
        "test_loss": float(test_metrics.get("val_loss", 0.0)),
        "test_precision": float(test_metrics["precision"]),
        "test_recall": float(test_metrics["recall"]),
        "test_f1": float(test_metrics["f1"]),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "in_vocab_f1": in_vocab_f1,
        "oov_f1": oov_f1,
        "per_entity": test_metrics["per_entity"],
        "error_counts": error_counts,
        "error_examples": error_examples,
        "avg_latency_ms": float(avg_latency_ms),
        "num_params": param_counts["num_params"],
        "trainable_params": param_counts["trainable_params"],
        "data_level": data_level,
        "data_stats": dataset_stats,
        "train_sents": len(train),
        "dev_sents": len(dev),
        "test_sents": len(test),
        "eval_samples": len(test),
        "word_vocab_size": len(wv),
        "char_vocab_size": len(cv),
        "num_tags": len(tag2id),
        "embedding_coverage": embedding_coverage,
        "job_logit_bias_delta": float(best_delta_b),
        "job_logit_bias_search": bias_search_log,
        "hardware": hardware,
        "model_family": "bilstm-crf",
        "optimizer": "Adam",
        "scheduler": "none",
        "confusion_matrix": confusion_matrix,
        "tags": run_tags,
        "history": history,
        "cfg": cfg,
    }
    metrics_path = out / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu metrics tại: {metrics_path}")

    if wb_run is not None:
        log_final_evaluation(
            wb_run,
            summary_metrics=metrics_payload,
            per_entity=test_metrics["per_entity"],
            error_counts=error_counts,
            error_examples=error_examples,
            sentence_records=sentence_records,
            confusion_matrix=confusion_matrix,
        )
        wb_run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình BiLSTM-CRF cho NER")
    parser.add_argument("--config", default="configs/bilstm_crf.yaml", help="Đường dẫn file config YAML")
    parser.add_argument("--seed", type=int, default=None, help="Override train.seed trong config")
    parser.add_argument("--out_dir", type=str, default=None, help="Override train.out_dir trong config")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.epochs trong config")
    parser.add_argument("--use_wandb", action="store_true", default=None, help="Bật logging lên Weights & Biases")
    parser.add_argument("--wandb_entity", type=str, default=None, help="Username hoặc Team trên W&B")
    parser.add_argument("--wandb_group", type=str, default=None, help="Tên group trên W&B")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Tên run trên W&B")
    parser.add_argument("--wandb_tags", nargs="*", default=None, help="Danh sách tag bổ sung cho W&B")
    parser.add_argument("--resume", action="store_true", help="Tiếp tục huấn luyện từ out_dir/latest.pt nếu tồn tại")
    args = parser.parse_args()
    main(
        args.config,
        seed=args.seed,
        out_dir=args.out_dir,
        epochs=args.epochs,
        use_wandb=args.use_wandb,
        wandb_entity=args.wandb_entity,
        wandb_group=args.wandb_group,
        wandb_run_name=args.wandb_run_name,
        wandb_tags=args.wandb_tags,
        resume=args.resume,
    )
