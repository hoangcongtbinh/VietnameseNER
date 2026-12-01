"""Đồng bộ các file metrics đã lưu sẵn trong checkpoints/ và outputs/ lên Weights & Biases."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SUMMARY_KEY_MAP = {
    "best_dev_f1": "best_dev_f1",
    "test_precision": "precision",
    "precision": "precision",
    "test_recall": "recall",
    "recall": "recall",
    "test_f1": "f1",
    "f1": "f1",
    "test_macro_f1": "macro_f1",
    "macro_f1": "macro_f1",
    "avg_latency_ms": "avg_latency_ms",
    "in_vocab_f1": "in_vocab_f1",
    "oov_f1": "oov_f1",
}

COMPARISON_KEYS = (
    "precision",
    "recall",
    "f1",
    "macro_f1",
    "best_dev_f1",
    "avg_latency_ms",
    "in_vocab_f1",
    "oov_f1",
)


def extract_canonical_summary(payload: Dict[str, Any]) -> Dict[str, float]:
    """Chuẩn hóa tên metric về bộ key thống nhất trên W&B."""
    summary: Dict[str, float] = {}
    for src_key, dst_key in SUMMARY_KEY_MAP.items():
        if src_key in payload and payload[src_key] is not None:
            summary[dst_key] = float(payload[src_key])
    return summary


def sync_checkpoint_run(
    metrics_path: Path,
    project: str,
    entity: Optional[str],
    dry_run: bool,
) -> str:
    """Đẩy toàn bộ history theo epoch và summary của một checkpoint metrics.json lên W&B."""
    with open(metrics_path, "r", encoding="utf-8") as f:
        payload: Dict[str, Any] = json.load(f)

    run_name = metrics_path.parent.name
    history: List[Dict[str, Any]] = payload.get("history", [])
    summary = extract_canonical_summary(payload)

    if dry_run:
        print(f"[DRY-RUN] Checkpoint run '{run_name}': {len(history)} epochs, summary={summary}")
        return run_name

    import wandb

    run = wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        config=payload.get("cfg", {}),
        tags=["synced-checkpoint"],
        reinit=True,
    )
    for row in history:
        run.log({k: v for k, v in row.items() if isinstance(v, (int, float))})
    for k, v in summary.items():
        run.summary[k] = v
    run.finish()
    print(f"[OK] Đã đẩy checkpoint '{run_name}' ({len(history)} epochs) lên W&B.")
    return run_name


def sync_comparison_metrics(
    comparison_path: Path,
    synced_names: set,
    project: str,
    entity: Optional[str],
    dry_run: bool,
) -> None:
    """Đẩy kết quả tổng hợp trong outputs/comparison_metrics.json lên W&B."""
    with open(comparison_path, "r", encoding="utf-8") as f:
        entries: List[Dict[str, Any]] = json.load(f)

    if not entries:
        return

    for entry in entries:
        model_name = str(entry.get("model", "unknown"))
        metrics = {k: float(entry[k]) for k in COMPARISON_KEYS if k in entry and entry[k] is not None}
        if model_name in synced_names:
            continue

        if dry_run:
            print(f"[DRY-RUN] Comparison run '{model_name}': metrics={metrics}")
            continue

        import wandb

        run = wandb.init(
            project=project,
            entity=entity,
            name=model_name,
            config={"model": model_name, "source": str(comparison_path.relative_to(ROOT))},
            tags=["synced-comparison"],
            reinit=True,
        )
        run.log(metrics)
        for k, v in metrics.items():
            run.summary[k] = v
        run.finish()
        print(f"[OK] Đã đẩy kết quả '{model_name}' lên W&B.")

    if dry_run:
        print(f"[DRY-RUN] Comparison table: {len(entries)} models từ {comparison_path.name}")
        return

    import wandb

    run = wandb.init(
        project=project,
        entity=entity,
        name="comparison-summary",
        tags=["comparison-table"],
        reinit=True,
    )
    columns = ["model"] + list(COMPARISON_KEYS)
    rows = [[entry.get("model", "")] + [entry.get(k) for k in COMPARISON_KEYS] for entry in entries]
    run.log({"comparison_table": wandb.Table(columns=columns, data=rows)})
    run.finish()
    print(f"[OK] Đã đẩy bảng so sánh ({len(entries)} models) lên W&B.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Đồng bộ log đã lưu sẵn lên Weights & Biases")
    parser.add_argument("--project", default="vietnamese-ner", help="Tên project W&B")
    parser.add_argument("--entity", default=None, help="Username hoặc Team trên W&B (tùy chọn)")
    parser.add_argument("--include-test-run", action="store_true", help="Bao gồm cả checkpoints/test_run")
    parser.add_argument("--skip-comparison", action="store_true", help="Bỏ qua outputs/comparison_metrics.json")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in ra những gì sẽ đẩy, không gọi W&B")
    args = parser.parse_args()

    ckpt_root = ROOT / "checkpoints"
    synced_names = set()
    if ckpt_root.exists():
        for metrics_path in sorted(ckpt_root.glob("*/metrics.json")):
            if not args.include_test_run and metrics_path.parent.name == "test_run":
                continue
            name = sync_checkpoint_run(metrics_path, args.project, args.entity, args.dry_run)
            synced_names.add(name)

    comparison_path = ROOT / "outputs" / "comparison_metrics.json"
    if not args.skip_comparison and comparison_path.exists():
        sync_comparison_metrics(comparison_path, synced_names, args.project, args.entity, args.dry_run)

    if not synced_names and not comparison_path.exists():
        print("Không tìm thấy file metrics.json nào để đồng bộ.")


if __name__ == "__main__":
    main()
