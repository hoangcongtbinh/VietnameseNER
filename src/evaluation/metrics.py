from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from seqeval.scheme import IOB2


def compute_span_metrics(
    y_true: List[List[str]],
    y_pred: List[List[str]],
    digits: int = 4,
) -> Dict[str, Any]:
    p = precision_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)
    r = recall_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)
    f1 = f1_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)
    macro_f1 = f1_score(
        y_true, y_pred, mode="strict", scheme=IOB2, average="macro", zero_division=0
    )
    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, digits=digits, zero_division=0
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        mode="strict",
        scheme=IOB2,
        digits=digits,
        zero_division=0,
        output_dict=True,
    )

    per_entity: Dict[str, Dict[str, Any]] = {}
    summary_keys = {"micro avg", "macro avg", "weighted avg"}
    for key, val in report_dict.items():
        if key not in summary_keys and isinstance(val, dict):
            per_entity[str(key)] = {
                "precision": float(val.get("precision", 0.0)),
                "recall": float(val.get("recall", 0.0)),
                "f1": float(val.get("f1-score", 0.0)),
                "support": int(val.get("support", 0)),
            }

    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "macro_f1": float(macro_f1),
        "per_entity": per_entity,
        "report": report,
    }


def evaluate_prediction_file(file_path: str | Path) -> Dict[str, Any]:
    y_true: List[List[str]] = []
    y_pred: List[List[str]] = []

    cur_true: List[str] = []
    cur_pred: List[str] = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if cur_true:
                    y_true.append(cur_true)
                    y_pred.append(cur_pred)
                    cur_true, cur_pred = [], []
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                cur_true.append(parts[1])
                cur_pred.append(parts[2])

    if cur_true:
        y_true.append(cur_true)
        y_pred.append(cur_pred)

    return compute_span_metrics(y_true, y_pred)
