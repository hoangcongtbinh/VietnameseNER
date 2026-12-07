"""Chuẩn hóa khung logging lên Weights & Biases cho toàn bộ thí nghiệm NER (BiLSTM-CRF, Pretrained, LLM)."""

from __future__ import annotations

from collections import Counter
import platform
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from seqeval.scheme import Entities, IOB2
import torch

CANONICAL_SUMMARY_MAP: Dict[str, str] = {
    # Giai đoạn 1: kết quả tốt nhất trên tập dev trong lúc train
    "best_dev_f1": "dev/best_f1",
    "dev/best_f1": "dev/best_f1",
    # Giai đoạn 2: kết quả đánh giá cuối cùng trên tập test
    "test_precision": "test/precision",
    "precision": "test/precision",
    "test/precision": "test/precision",
    "test_recall": "test/recall",
    "recall": "test/recall",
    "test/recall": "test/recall",
    "test_f1": "test/f1",
    "f1": "test/f1",
    "test/f1": "test/f1",
    "test_macro_f1": "test/macro_f1",
    "macro_f1": "test/macro_f1",
    "test/macro_f1": "test/macro_f1",
    "in_vocab_f1": "test/in_vocab_f1",
    "test/in_vocab_f1": "test/in_vocab_f1",
    "oov_f1": "test/oov_f1",
    "test/oov_f1": "test/oov_f1",
    # Thông tin quá trình huấn luyện
    "train_time_sec": "train/time_sec",
    "train/time_sec": "train/time_sec",
    "avg_epoch_time_sec": "train/avg_epoch_time_sec",
    "train/avg_epoch_time_sec": "train/avg_epoch_time_sec",
    "best_epoch": "train/best_epoch",
    "train/best_epoch": "train/best_epoch",
    "epochs_trained": "train/epochs_trained",
    "train/epochs_trained": "train/epochs_trained",
    # Thông tin hệ thống & dữ liệu
    "avg_latency_ms": "system/avg_latency_ms",
    "system/avg_latency_ms": "system/avg_latency_ms",
    "num_params": "system/num_params",
    "system/num_params": "system/num_params",
    "trainable_params": "system/trainable_params",
    "system/trainable_params": "system/trainable_params",
    "train_sents": "system/train_sents",
    "system/train_sents": "system/train_sents",
    "dev_sents": "system/dev_sents",
    "system/dev_sents": "system/dev_sents",
    "test_sents": "system/test_sents",
    "system/test_sents": "system/test_sents",
    "total_samples": "system/total_samples",
    "system/total_samples": "system/total_samples",
    "eval_samples": "system/eval_samples",
    "system/eval_samples": "system/eval_samples",
    "word_vocab_size": "system/word_vocab_size",
    "system/word_vocab_size": "system/word_vocab_size",
    "char_vocab_size": "system/char_vocab_size",
    "system/char_vocab_size": "system/char_vocab_size",
    "num_tags": "system/num_tags",
    "system/num_tags": "system/num_tags",
    "embedding_coverage": "system/embedding_coverage",
    "system/embedding_coverage": "system/embedding_coverage",
}

EPOCH_METRIC_MAP: Dict[str, str] = {
    "epoch": "epoch",
    "train_loss": "train/loss",
    "train/loss": "train/loss",
    "val_loss": "val/loss",
    "val/loss": "val/loss",
    "dev_loss": "val/loss",
    "lr": "train/lr",
    "train/lr": "train/lr",
    "epoch_time_sec": "train/epoch_time_sec",
    "train/epoch_time_sec": "train/epoch_time_sec",
    "dev_precision": "dev/precision",
    "dev/precision": "dev/precision",
    "dev_recall": "dev/recall",
    "dev/recall": "dev/recall",
    "dev_f1": "dev/f1",
    "dev/f1": "dev/f1",
    "dev_macro_f1": "dev/macro_f1",
    "dev/macro_f1": "dev/macro_f1",
}

ERROR_COUNT_KEYS: Tuple[str, ...] = (
    "total_gold",
    "total_pred",
    "exact_match",
    "type_error",
    "boundary_error",
    "boundary_and_type_error",
    "false_negative_omission",
    "false_positive_hallucination",
    "total_error_events",
)


def collect_hardware_info(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Thu thập thông tin phần cứng & môi trường để lưu vào config/metrics.json (mục Experiments ACL)."""
    dev_type = device.type if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = "CPU"
    if dev_type == "cuda" and torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(device.index if device and device.index is not None else 0)
        except Exception:
            gpu_name = "CUDA GPU"
    return {
        "device": dev_type,
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or "none"),
        "platform": platform.platform(),
    }


def count_model_params(model: torch.nn.Module) -> Dict[str, int]:
    """Đếm tổng số tham số và số tham số được cập nhật (trainable) của mô hình."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "num_params": int(total),
        "trainable_params": int(trainable),
    }


def compute_split_stats(
    sents: Sequence[Tuple[Sequence[str], Sequence[str]]],
) -> Dict[str, Any]:
    """Thống kê số câu, số token và phân bố số lượng thực thể (span-level IOB2) cho 1 tập dữ liệu."""
    num_sents = len(sents)
    num_tokens = sum(len(toks) for toks, _ in sents)
    all_tags = [list(tags) for _, tags in sents]
    ent_lists = Entities(all_tags, scheme=IOB2, suffix=False).entities if all_tags else []
    ent_counter: Counter[str] = Counter()
    for sent_ents in ent_lists:
        for ent in sent_ents:
            ent_counter[str(ent.tag)] += 1
    return {
        "num_sents": int(num_sents),
        "num_tokens": int(num_tokens),
        "num_entities": int(sum(ent_counter.values())),
        "entity_counts": {k: int(v) for k, v in sorted(ent_counter.items())},
    }


def compute_dataset_stats(
    train: Sequence[Tuple[Sequence[str], Sequence[str]]],
    dev: Sequence[Tuple[Sequence[str], Sequence[str]]],
    test: Sequence[Tuple[Sequence[str], Sequence[str]]],
) -> Dict[str, Dict[str, Any]]:
    """Tổng hợp thống kê câu, token và phân bố thực thể cho cả 3 tập train / dev / test."""
    return {
        "train": compute_split_stats(train),
        "dev": compute_split_stats(dev),
        "test": compute_split_stats(test),
    }


def infer_data_level(cfg_data: Optional[Dict[str, Any]] = None, path_hint: Optional[str] = None) -> str:
    """Suy ra mức tách từ ('word' hoặc 'syllable') từ config hoặc đường dẫn file dữ liệu."""
    if cfg_data:
        if cfg_data.get("level"):
            return str(cfg_data["level"]).lower()
        for key in ("train", "dev", "test"):
            val = str(cfg_data.get(key, "")).lower()
            if "syllable" in val:
                return "syllable"
            if "word" in val:
                return "word"
    if path_hint:
        low = str(path_hint).lower()
        if "syllable" in low:
            return "syllable"
        if "word" in low:
            return "word"
    return "word"


def build_run_metadata(
    model_family: str,
    level: str,
    seed: Optional[int] = None,
    extra_tags: Optional[Iterable[str]] = None,
) -> Tuple[str, List[str]]:
    """Tạo group và danh sách tags chuẩn hóa để dễ lọc/nhóm thí nghiệm trên W&B."""
    group = f"{model_family}-{level}"
    tags: List[str] = [model_family, f"level:{level}"]
    if seed is not None:
        tags.append(f"seed:{seed}")
    if extra_tags:
        for tag in extra_tags:
            if tag and tag not in tags:
                tags.append(str(tag))
    return group, tags


def init_wandb_run(
    project: str,
    name: str,
    config: Dict[str, Any],
    entity: Optional[str] = None,
    group: Optional[str] = None,
    job_type: str = "train",
    tags: Optional[List[str]] = None,
    reinit: bool = False,
) -> Any:
    """Khởi tạo W&B run an toàn (trả về None nếu wandb chưa cài hoặc gặp lỗi)."""
    try:
        import wandb

        run = wandb.init(
            project=project,
            entity=entity,
            name=name,
            group=group,
            job_type=job_type,
            tags=tags or [],
            config=config,
            reinit=reinit,
        )
        if run is not None and job_type == "train" and hasattr(run, "define_metric"):
            try:
                run.define_metric("epoch")
                run.define_metric("train/*", step_metric="epoch")
                run.define_metric("dev/*", step_metric="epoch")
            except Exception:
                pass
        return run
    except Exception as exc:
        print(f"W&B disabled: {exc}")
        return None


def format_epoch_metrics(record: Dict[str, Any]) -> Dict[str, float]:
    """Chuẩn hóa key log từng epoch sang namespace 'train/*' và 'dev/*' trên W&B."""
    formatted: Dict[str, float] = {}
    for src_key, val in record.items():
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        dst_key = EPOCH_METRIC_MAP.get(src_key, src_key)
        formatted[dst_key] = float(val) if dst_key != "epoch" else int(val)
    return formatted


def extract_canonical_summary(payload: Dict[str, Any]) -> Dict[str, float]:
    """Chuẩn hóa tên metric từ metrics.json về bộ key phân nhóm (dev/, test/, train/, system/) trên W&B."""
    summary: Dict[str, float] = {}
    for src_key, dst_key in CANONICAL_SUMMARY_MAP.items():
        if src_key in payload and payload[src_key] is not None:
            val = payload[src_key]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                summary[dst_key] = float(val)
    if "system/eval_samples" not in summary:
        if "system/test_sents" in summary:
            summary["system/eval_samples"] = summary["system/test_sents"]
        elif "system/total_samples" in summary:
            summary["system/eval_samples"] = summary["system/total_samples"]
    return summary


def _format_error_example_row(err_type: str, item: Dict[str, Any]) -> List[Any]:
    sent_idx = int(item.get("sent_idx", -1))
    sentence = str(item.get("sentence", ""))
    if err_type == "type_error":
        gold = f"{item.get('text', '')} [{item.get('gold_tag', '')}]"
        pred = f"{item.get('text', '')} [{item.get('pred_tag', '')}]"
    elif err_type == "boundary_error":
        tag = item.get("tag", "")
        subtype = item.get("subtype", "")
        gold = f"{item.get('gold_text', '')} [{tag}]"
        pred = f"{item.get('pred_text', '')} [{tag}] ({subtype})" if subtype else f"{item.get('pred_text', '')} [{tag}]"
    elif err_type == "boundary_and_type_error":
        gold = f"{item.get('gold_text', '')} [{item.get('gold_tag', '')}]"
        pred = f"{item.get('pred_text', '')} [{item.get('pred_tag', '')}]"
    elif err_type == "false_negative":
        gold = f"{item.get('text', '')} [{item.get('tag', '')}]"
        pred = "(omitted)"
    elif err_type == "false_positive":
        gold = "(none)"
        pred = f"{item.get('text', '')} [{item.get('tag', '')}]"
    else:
        gold = str(item.get("gold_text", item.get("text", "")))
        pred = str(item.get("pred_text", ""))
    return [err_type, sent_idx, gold, pred, sentence]


def _format_entities_str(entities: List[Dict[str, Any]]) -> str:
    return "; ".join(f"{e.get('text', '')} [{e.get('label', '')}]" for e in entities)


def log_final_evaluation(
    wb_run: Any,
    summary_metrics: Dict[str, Any],
    per_entity: Optional[Dict[str, Dict[str, Any]]] = None,
    error_counts: Optional[Dict[str, Any]] = None,
    error_examples: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    sentence_records: Optional[List[Dict[str, Any]]] = None,
    confusion_matrix: Optional[Dict[str, Any]] = None,
) -> None:
    """Đẩy summary tổng hợp, F1 từng loại thực thể (table + scalar) và phân tích lỗi lên W&B."""
    if wb_run is None:
        return

    import wandb

    final_log: Dict[str, Any] = {}
    canonical = extract_canonical_summary(summary_metrics)
    for k, v in canonical.items():
        wb_run.summary[k] = v
        final_log[k] = v

    if per_entity:
        per_entity_rows = []
        for ent, vals in sorted(per_entity.items()):
            p = float(vals.get("precision", 0.0))
            r = float(vals.get("recall", 0.0))
            f1 = float(vals.get("f1", 0.0))
            sup = int(vals.get("support", 0))
            per_entity_rows.append([ent, p, r, f1, sup])
            wb_run.summary[f"per_entity/{ent}_f1"] = f1
            final_log[f"per_entity/{ent}_f1"] = f1
        if per_entity_rows:
            per_entity_table = wandb.Table(
                columns=["entity", "precision", "recall", "f1", "support"],
                data=per_entity_rows,
            )
            final_log["per_entity_metrics"] = per_entity_table
            if hasattr(wandb, "plot") and hasattr(wandb.plot, "bar"):
                final_log["per_entity_f1_bar"] = wandb.plot.bar(
                    per_entity_table,
                    "entity",
                    "f1",
                    title="F1 theo từng loại thực thể",
                )

    if error_counts:
        err_rows = []
        for key in ERROR_COUNT_KEYS:
            if key in error_counts and error_counts[key] is not None:
                val = int(error_counts[key])
                wb_run.summary[f"errors/{key}"] = val
                final_log[f"errors/{key}"] = val
                err_rows.append([key, val])
        if err_rows:
            err_table = wandb.Table(
                columns=["category", "count"],
                data=err_rows,
            )
            final_log["error_breakdown"] = err_table
            if hasattr(wandb, "plot") and hasattr(wandb.plot, "bar"):
                final_log["error_breakdown_bar"] = wandb.plot.bar(
                    err_table,
                    "category",
                    "count",
                    title="Phân bố lỗi theo loại",
                )

    if error_examples:
        ex_rows = []
        for err_type, items in sorted(error_examples.items()):
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict):
                    ex_rows.append(_format_error_example_row(str(err_type), item))
        if ex_rows:
            final_log["error_examples"] = wandb.Table(
                columns=["error_type", "sent_idx", "gold", "pred", "sentence"],
                data=ex_rows,
            )

    if sentence_records:
        sent_rows = [
            [
                int(rec.get("sent_idx", -1)),
                str(rec.get("status", "")),
                ",".join(rec.get("error_types", [])),
                str(rec.get("sentence", "")),
                " ".join(rec.get("gold_bio", [])),
                " ".join(rec.get("pred_bio", [])),
                _format_entities_str(rec.get("gold_entities", [])),
                _format_entities_str(rec.get("pred_entities", [])),
            ]
            for rec in sentence_records
        ]
        final_log["sentence_predictions"] = wandb.Table(
            columns=[
                "sent_idx",
                "status",
                "error_types",
                "sentence",
                "gold_bio",
                "pred_bio",
                "gold_entities",
                "pred_entities",
            ],
            data=sent_rows,
        )

    test_bar_keys = (
        ("test/precision", "Precision"),
        ("test/recall", "Recall"),
        ("test/f1", "Micro-F1"),
        ("test/macro_f1", "Macro-F1"),
        ("test/in_vocab_f1", "In-Vocab F1"),
        ("test/oov_f1", "OOV F1"),
    )
    test_bar_rows = [
        [label, float(canonical[key])]
        for key, label in test_bar_keys
        if key in canonical
    ]
    if test_bar_rows:
        test_table = wandb.Table(columns=["metric", "score"], data=test_bar_rows)
        final_log["test_metrics_summary"] = test_table
        if hasattr(wandb, "plot") and hasattr(wandb.plot, "bar"):
            final_log["test_metrics_bar"] = wandb.plot.bar(
                test_table,
                "metric",
                "score",
                title="Chỉ số tổng thể tập Test",
            )

    if confusion_matrix and confusion_matrix.get("labels") and confusion_matrix.get("matrix"):
        cm_labels = [str(lbl) for lbl in confusion_matrix["labels"]]
        cm_matrix = confusion_matrix["matrix"]
        cm_rows = [[lbl, *[int(v) for v in row]] for lbl, row in zip(cm_labels, cm_matrix)]
        final_log["confusion_matrix_table"] = wandb.Table(
            columns=["gold \\ pred", *cm_labels],
            data=cm_rows,
        )

    if final_log:
        wb_run.log(final_log)
