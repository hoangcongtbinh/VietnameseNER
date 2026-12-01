"""Đồng bộ các file metrics đã lưu sẵn trong checkpoints/ và outputs/ (bao gồm cả LLM) lên Weights & Biases."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_oov import compute_oov_metrics, parse_prediction_file
from src.data_loader.conll_dataset import read_conll
from src.evaluation.metrics import evaluate_prediction_file
from src.evaluation.wandb_logger import (
    build_run_metadata,
    extract_canonical_summary,
    format_epoch_metrics,
    infer_data_level,
    init_wandb_run,
    log_final_evaluation,
)
from src.llm_experiments.error_analysis import analyze_span_errors

COMPARISON_KEYS = (
    "eval_samples",
    "precision",
    "recall",
    "f1",
    "macro_f1",
    "best_dev_f1",
    "avg_latency_ms",
    "in_vocab_f1",
    "oov_f1",
    "train_time_sec",
    "num_params",
)


def _infer_model_family(run_name: str, payload: Dict[str, Any]) -> str:
    if payload.get("model_family"):
        return str(payload["model_family"])
    cfg_model_name = str(payload.get("cfg", {}).get("model", {}).get("name", "")).lower()
    low = f"{run_name} {cfg_model_name}".lower()
    if "xlm" in low:
        return "xlm-r"
    if "phobert" in low:
        return "phobert"
    if "bilstm" in low or "lstm" in low:
        return "bilstm-crf"
    if "llm" in low:
        return "llm"
    return "ner"


def sync_checkpoint_run(
    metrics_path: Path,
    project: str,
    entity: Optional[str],
    dry_run: bool,
    fallback_train_conll: Optional[Path] = None,
) -> str:
    """Đẩy toàn bộ history theo epoch, summary, per_entity và error_counts của một checkpoint metrics.json lên W&B."""
    with open(metrics_path, "r", encoding="utf-8") as f:
        payload: Dict[str, Any] = json.load(f)

    run_name = metrics_path.parent.name
    history: List[Dict[str, Any]] = payload.get("history", [])
    summary = extract_canonical_summary(payload)
    per_entity: Dict[str, Dict[str, Any]] = payload.get("per_entity") or {}
    error_counts: Optional[Dict[str, Any]] = payload.get("error_counts")
    error_examples: Optional[Dict[str, List[Dict[str, Any]]]] = payload.get("error_examples")

    pred_path = metrics_path.parent / "test_pred.tsv"
    if pred_path.exists():
        if not per_entity or "test/macro_f1" not in summary:
            eval_m = evaluate_prediction_file(pred_path)
            per_entity = per_entity or eval_m.get("per_entity", {})
            summary.setdefault("test/macro_f1", float(eval_m["macro_f1"]))
        need_preds = (
            not error_counts
            or not error_examples
            or "system/eval_samples" not in summary
            or "test/oov_f1" not in summary
            or "test/in_vocab_f1" not in summary
        )
        if need_preds:
            pred_sents = parse_prediction_file(pred_path)
            summary.setdefault("system/eval_samples", float(len(pred_sents)))
            if not error_counts or not error_examples:
                err_analysis = analyze_span_errors(pred_sents, max_examples_per_type=5)
                error_counts = error_counts or err_analysis["counts"]
                error_examples = error_examples or err_analysis["examples"]
            if "test/oov_f1" not in summary or "test/in_vocab_f1" not in summary:
                cfg_train_str = payload.get("cfg", {}).get("data", {}).get("train")
                train_path = Path(cfg_train_str) if cfg_train_str else fallback_train_conll
                if train_path is not None and not train_path.is_absolute():
                    train_path = ROOT / train_path
                if train_path is not None and train_path.exists():
                    train_sents = read_conll(train_path)
                    train_vocab = {tok.lower() for toks, _ in train_sents for tok in toks}
                    oov_res = compute_oov_metrics(pred_sents, train_vocab, lower=True)
                    summary.setdefault("test/in_vocab_f1", float(oov_res["in_vocab"]["f1"]))
                    summary.setdefault("test/oov_f1", float(oov_res["oov"]["f1"]))

    model_family = _infer_model_family(run_name, payload)
    data_level = str(
        payload.get("data_level") or infer_data_level(payload.get("cfg", {}).get("data"))
    )
    seed = payload.get("cfg", {}).get("train", {}).get("seed")
    group, default_tags = build_run_metadata(
        model_family=model_family,
        level=data_level,
        seed=seed,
        extra_tags=payload.get("tags") or ["synced-checkpoint"],
    )
    if "synced-checkpoint" not in default_tags:
        default_tags.append("synced-checkpoint")

    if dry_run:
        print(
            f"[DRY-RUN] Checkpoint '{run_name}' (group={group}): "
            f"{len(history)} epochs, {len(per_entity)} entity types, "
            f"error_counts={'yes' if error_counts else 'no'}, "
            f"error_examples={'yes' if error_examples else 'no'}, "
            f"summary_keys={sorted(summary.keys())}"
        )
        return run_name

    wb_config = dict(payload.get("cfg", {}))
    if payload.get("hardware"):
        wb_config["hardware"] = payload["hardware"]
    wb_config["data_level"] = data_level
    wb_config["model_family"] = model_family

    run = init_wandb_run(
        project=project,
        entity=entity,
        name=run_name,
        group=group,
        job_type="train",
        tags=default_tags,
        config=wb_config,
        reinit=True,
    )
    if run is None:
        return run_name

    for row in history:
        run.log(format_epoch_metrics(row))
    log_final_evaluation(
        run,
        summary_metrics=summary,
        per_entity=per_entity,
        error_counts=error_counts,
        error_examples=error_examples,
    )
    run.finish()
    print(
        f"[OK] Đã đẩy checkpoint '{run_name}' "
        f"({len(history)} epochs, {len(per_entity)} entity types) lên W&B."
    )
    return run_name


def sync_llm_runs(
    outputs_dir: Path,
    project: str,
    entity: Optional[str],
    dry_run: bool,
    train_conll: Optional[Path] = None,
) -> Set[str]:
    """Đẩy các kết quả thí nghiệm LLM trong outputs/llm_predictions_*.json lên W&B."""
    synced: Set[str] = set()
    if not outputs_dir.exists():
        return synced

    train_vocab = None
    if train_conll is not None and train_conll.exists():
        train_sents = read_conll(train_conll)
        train_vocab = {tok.lower() for toks, _ in train_sents for tok in toks}

    for json_path in sorted(outputs_dir.glob("llm_predictions_*.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            payload: Dict[str, Any] = json.load(f)

        run_name = json_path.stem
        per_entity: Dict[str, Dict[str, Any]] = payload.get("per_entity") or {}
        error_counts: Optional[Dict[str, Any]] = payload.get("error_counts")
        error_examples: Optional[Dict[str, List[Dict[str, Any]]]] = payload.get("error_examples")
        txt_path = json_path.with_suffix(".txt")

        if txt_path.exists():
            if not per_entity or payload.get("macro_f1") is None:
                eval_m = evaluate_prediction_file(txt_path)
                per_entity = per_entity or eval_m.get("per_entity", {})
                payload.setdefault("macro_f1", float(eval_m["macro_f1"]))
            if (
                not error_counts
                or not error_examples
                or payload.get("oov_f1") is None
                or payload.get("eval_samples") is None
            ):
                pred_sents = parse_prediction_file(txt_path)
                payload.setdefault("eval_samples", len(pred_sents))
                if not error_counts or not error_examples:
                    err_analysis = analyze_span_errors(pred_sents, max_examples_per_type=5)
                    error_counts = error_counts or err_analysis["counts"]
                    error_examples = error_examples or err_analysis["examples"]
                if train_vocab is not None and payload.get("oov_f1") is None:
                    oov_res = compute_oov_metrics(pred_sents, train_vocab, lower=True)
                    payload["in_vocab_f1"] = float(oov_res["in_vocab"]["f1"])
                    payload["oov_f1"] = float(oov_res["oov"]["f1"])

        summary = extract_canonical_summary(payload)
        data_level = str(payload.get("data_level") or "word")
        shot_type = str(payload.get("shot_type") or "unknown")
        provider = str(payload.get("provider") or "unknown")
        dataset = str(payload.get("dataset") or "phoner")
        group, tags = build_run_metadata(
            model_family="llm",
            level=data_level,
            extra_tags=[f"shot:{shot_type}", f"provider:{provider}", f"dataset:{dataset}", "synced-llm"],
        )

        if dry_run:
            print(
                f"[DRY-RUN] LLM run '{run_name}' (group={group}): "
                f"{len(per_entity)} entity types, error_counts={'yes' if error_counts else 'no'}, "
                f"error_examples={'yes' if error_examples else 'no'}, "
                f"summary_keys={sorted(summary.keys())}"
            )
            synced.add(run_name)
            continue

        run = init_wandb_run(
            project=project,
            entity=entity,
            name=run_name,
            group=group,
            job_type="eval",
            tags=tags,
            config={
                "model_family": "llm",
                "provider": provider,
                "model": payload.get("model"),
                "dataset": dataset,
                "data_level": data_level,
                "shot_type": shot_type,
                "batch_size": payload.get("batch_size"),
                "total_samples": payload.get("total_samples"),
                "source": str(json_path.relative_to(ROOT)),
            },
            reinit=True,
        )
        if run is None:
            continue

        log_final_evaluation(
            run,
            summary_metrics=summary,
            per_entity=per_entity,
            error_counts=error_counts,
            error_examples=error_examples,
        )
        run.finish()
        synced.add(run_name)
        print(f"[OK] Đã đẩy LLM run '{run_name}' ({len(per_entity)} entity types) lên W&B.")

    return synced


def sync_comparison_metrics(
    comparison_path: Path,
    synced_names: set,
    project: str,
    entity: Optional[str],
    dry_run: bool,
) -> None:
    """Đẩy kết quả tổng hợp trong outputs/comparison_metrics.json (và bảng per-entity) lên W&B."""
    with open(comparison_path, "r", encoding="utf-8") as f:
        entries: List[Dict[str, Any]] = json.load(f)

    if not entries:
        return

    for entry in entries:
        model_name = str(entry.get("model", "unknown"))
        if model_name in synced_names:
            continue

        summary = extract_canonical_summary(entry)
        per_entity = entry.get("per_entity") or {}
        error_counts = entry.get("error_counts")
        error_examples = entry.get("error_examples")

        if dry_run:
            print(f"[DRY-RUN] Comparison run '{model_name}': summary_keys={sorted(summary.keys())}")
            continue

        run = init_wandb_run(
            project=project,
            entity=entity,
            name=model_name,
            group="comparison",
            job_type="eval",
            tags=["synced-comparison"],
            config={"model": model_name, "source": str(comparison_path.relative_to(ROOT))},
            reinit=True,
        )
        if run is None:
            continue
        log_final_evaluation(
            run,
            summary_metrics=summary,
            per_entity=per_entity,
            error_counts=error_counts,
            error_examples=error_examples,
        )
        run.finish()
        print(f"[OK] Đã đẩy kết quả '{model_name}' lên W&B.")

    all_entities = sorted(
        {ent for entry in entries for ent in (entry.get("per_entity") or {}).keys()}
    )

    if dry_run:
        print(
            f"[DRY-RUN] Comparison table: {len(entries)} models, "
            f"{len(all_entities)} entity types từ {comparison_path.name}"
        )
        return

    import wandb

    run = init_wandb_run(
        project=project,
        entity=entity,
        name="comparison-summary",
        group="comparison",
        job_type="summary",
        tags=["comparison-table"],
        config={"num_models": len(entries), "source": str(comparison_path.relative_to(ROOT))},
        reinit=True,
    )
    if run is None:
        return

    columns = ["model"] + list(COMPARISON_KEYS)
    rows = [[entry.get("model", "")] + [entry.get(k) for k in COMPARISON_KEYS] for entry in entries]
    log_payload: Dict[str, Any] = {"comparison_table": wandb.Table(columns=columns, data=rows)}

    if all_entities:
        ent_columns = ["model"] + all_entities
        ent_rows = [
            [entry.get("model", "")]
            + [
                (entry.get("per_entity") or {}).get(ent, {}).get("f1")
                for ent in all_entities
            ]
            for entry in entries
        ]
        log_payload["per_entity_f1_comparison"] = wandb.Table(columns=ent_columns, data=ent_rows)

    run.log(log_payload)
    run.finish()
    print(f"[OK] Đã đẩy bảng so sánh ({len(entries)} models) lên W&B.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Đồng bộ log đã lưu sẵn lên Weights & Biases")
    parser.add_argument("--project", default="vietnamese-ner", help="Tên project W&B")
    parser.add_argument("--entity", default=None, help="Username hoặc Team trên W&B (tùy chọn)")
    parser.add_argument("--include-test-run", action="store_true", help="Bao gồm cả checkpoints/test_run")
    parser.add_argument("--skip-llm", action="store_true", help="Bỏ qua các file outputs/llm_predictions_*.json")
    parser.add_argument("--skip-comparison", action="store_true", help="Bỏ qua outputs/comparison_metrics.json")
    parser.add_argument(
        "--train-conll",
        default="data/processed/word/train.conll",
        help="File train.conll để tính In-Vocab/OOV F1 bổ sung cho LLM nếu thiếu",
    )
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in ra những gì sẽ đẩy, không gọi W&B")
    args = parser.parse_args()

    train_conll = ROOT / args.train_conll if args.train_conll else None

    ckpt_root = ROOT / "checkpoints"
    synced_names: Set[str] = set()
    if ckpt_root.exists():
        for metrics_path in sorted(ckpt_root.glob("*/metrics.json")):
            if not args.include_test_run and metrics_path.parent.name == "test_run":
                continue
            name = sync_checkpoint_run(
                metrics_path,
                args.project,
                args.entity,
                args.dry_run,
                fallback_train_conll=train_conll,
            )
            synced_names.add(name)

    outputs_dir = ROOT / "outputs"
    if not args.skip_llm and outputs_dir.exists():
        synced_names |= sync_llm_runs(
            outputs_dir,
            args.project,
            args.entity,
            args.dry_run,
            train_conll=train_conll,
        )

    comparison_path = outputs_dir / "comparison_metrics.json"
    if not args.skip_comparison and comparison_path.exists():
        sync_comparison_metrics(comparison_path, synced_names, args.project, args.entity, args.dry_run)

    if not synced_names and not comparison_path.exists():
        print("Không tìm thấy file metrics.json nào để đồng bộ.")


if __name__ == "__main__":
    main()
