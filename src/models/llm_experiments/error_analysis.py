from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Tuple

# Đảm bảo root project nằm trong sys.path khi chạy trực tiếp file
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from seqeval.scheme import Entities, IOB2

from scripts.analyze_oov import compute_oov_metrics, parse_prediction_file
from src.data_loader.conll_dataset import read_conll

PHONER_LABELS: Tuple[str, ...] = (
    "PATIENT_ID",
    "NAME",
    "AGE",
    "GENDER",
    "JOB",
    "LOCATION",
    "ORGANIZATION",
    "SYMPTOM_AND_DISEASE",
    "TRANSPORTATION",
    "DATE",
)

Span = Tuple[str, int, int]  # (tag, start, end_exclusive)


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gold_count": tp + fn,
        "pred_count": tp + fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _span_text(tokens: Sequence[str], start: int, end: int) -> str:
    return " ".join(tokens[start:end])


def _overlap_len(a: Span, b: Span) -> int:
    return max(0, min(a[2], b[2]) - max(a[1], b[1]))


def _greedy_match_overlapping(
    gold_indices: List[int],
    pred_indices: List[int],
    gold_spans: List[Span],
    pred_spans: List[Span],
    require_same_tag: bool,
) -> List[Tuple[int, int]]:
    """
    Ghép cặp 1-1 tham lam các span có giao nhau (overlap > 0), ưu tiên cặp có độ dài
    giao lớn nhất và chênh lệch độ dài nhỏ nhất.
    """
    candidates: List[Tuple[int, int, int, int]] = []
    for gi in gold_indices:
        g = gold_spans[gi]
        for pi in pred_indices:
            p = pred_spans[pi]
            if require_same_tag and g[0] != p[0]:
                continue
            ov = _overlap_len(g, p)
            if ov > 0:
                len_diff = abs((g[2] - g[1]) - (p[2] - p[1]))
                candidates.append((ov, -len_diff, gi, pi))

    candidates.sort(reverse=True)
    used_g = set()
    used_p = set()
    matched: List[Tuple[int, int]] = []
    for _, _, gi, pi in candidates:
        if gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            matched.append((gi, pi))
    return matched


def compute_per_label_metrics(
    pred_sents: Sequence[Sequence[Tuple[str, str, str]]],
    labels: Sequence[str] = PHONER_LABELS,
) -> Dict[str, Any]:
    """
    Tính Precision, Recall, F1 (strict IOB2) cho từng nhãn và tổng thể (micro/macro).
    """
    all_true = [[item[1] for item in sent] for sent in pred_sents]
    all_pred = [[item[2] for item in sent] for sent in pred_sents]

    gold_entities = Entities(all_true, scheme=IOB2, suffix=False).entities
    pred_entities = Entities(all_pred, scheme=IOB2, suffix=False).entities

    tp_by_label: Counter[str] = Counter()
    fp_by_label: Counter[str] = Counter()
    fn_by_label: Counter[str] = Counter()

    observed_labels = set(labels)
    for g_ents, p_ents in zip(gold_entities, pred_entities):
        g_set = {(e.tag, e.start, e.end) for e in g_ents}
        p_set = {(e.tag, e.start, e.end) for e in p_ents}

        for tag, _, _ in g_set & p_set:
            tp_by_label[tag] += 1
            observed_labels.add(tag)
        for tag, _, _ in p_set - g_set:
            fp_by_label[tag] += 1
            observed_labels.add(tag)
        for tag, _, _ in g_set - p_set:
            fn_by_label[tag] += 1
            observed_labels.add(tag)

    per_label: Dict[str, Dict[str, Any]] = {}
    for label in sorted(observed_labels):
        per_label[label] = _prf(tp_by_label[label], fp_by_label[label], fn_by_label[label])

    total_tp = sum(tp_by_label.values())
    total_fp = sum(fp_by_label.values())
    total_fn = sum(fn_by_label.values())
    micro = _prf(total_tp, total_fp, total_fn)

    active_labels = [m for m in per_label.values() if m["gold_count"] > 0 or m["pred_count"] > 0]
    macro_f1 = (
        sum(m["f1"] for m in active_labels) / len(active_labels)
        if active_labels
        else 0.0
    )

    return {
        "micro": micro,
        "macro_f1": macro_f1,
        "per_label": per_label,
    }


def analyze_span_errors(
    pred_sents: Sequence[Sequence[Tuple[str, str, str]]],
    max_examples_per_type: int = 10,
) -> Dict[str, Any]:
    """
    Phân loại lỗi ở mức entity span (IOB2 strict) đảm bảo bảo toàn số lượng:
      - total_gold == exact_match + type_error + boundary_error + boundary_and_type_error + false_negative
      - total_pred == exact_match + type_error + boundary_error + boundary_and_type_error + false_positive
    """
    all_true = [[item[1] for item in sent] for sent in pred_sents]
    all_pred = [[item[2] for item in sent] for sent in pred_sents]

    gold_entities = Entities(all_true, scheme=IOB2, suffix=False).entities
    pred_entities = Entities(all_pred, scheme=IOB2, suffix=False).entities

    counts: Counter[str] = Counter()
    boundary_subtypes: Counter[str] = Counter()
    type_confusions: Counter[Tuple[str, str]] = Counter()
    boundary_by_label: Counter[str] = Counter()
    fn_by_label: Counter[str] = Counter()
    fp_by_label: Counter[str] = Counter()

    examples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for sent_idx, (sent, g_ents, p_ents) in enumerate(
        zip(pred_sents, gold_entities, pred_entities)
    ):
        tokens = [item[0] for item in sent]
        g_spans: List[Span] = [(e.tag, e.start, e.end) for e in g_ents]
        p_spans: List[Span] = [(e.tag, e.start, e.end) for e in p_ents]

        counts["total_gold"] += len(g_spans)
        counts["total_pred"] += len(p_spans)

        # 1. Exact Match (TP)
        p_lookup: Dict[Span, List[int]] = defaultdict(list)
        for pi, p in enumerate(p_spans):
            p_lookup[p].append(pi)

        matched_g = set()
        matched_p = set()
        for gi, g in enumerate(g_spans):
            if p_lookup[g]:
                pi = p_lookup[g].pop(0)
                matched_g.add(gi)
                matched_p.add(pi)
                counts["exact_match"] += 1

        rem_g = [gi for gi in range(len(g_spans)) if gi not in matched_g]
        rem_p = [pi for pi in range(len(p_spans)) if pi not in matched_p]

        # 2. Type Error (đúng ranh giới [start, end), sai nhãn)
        p_by_bounds: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for pi in rem_p:
            p = p_spans[pi]
            p_by_bounds[(p[1], p[2])].append(pi)

        for gi in list(rem_g):
            g = g_spans[gi]
            bounds = (g[1], g[2])
            if p_by_bounds[bounds]:
                pi = p_by_bounds[bounds].pop(0)
                p = p_spans[pi]
                matched_g.add(gi)
                matched_p.add(pi)
                counts["type_error"] += 1
                type_confusions[(g[0], p[0])] += 1
                if len(examples["type_error"]) < max_examples_per_type:
                    examples["type_error"].append(
                        {
                            "sent_idx": sent_idx,
                            "text": _span_text(tokens, g[1], g[2]),
                            "gold_tag": g[0],
                            "pred_tag": p[0],
                            "sentence": " ".join(tokens),
                        }
                    )

        rem_g = [gi for gi in range(len(g_spans)) if gi not in matched_g]
        rem_p = [pi for pi in range(len(p_spans)) if pi not in matched_p]

        # 3. Boundary Error (đúng nhãn, lệch ranh giới có giao nhau)
        boundary_pairs = _greedy_match_overlapping(
            rem_g, rem_p, g_spans, p_spans, require_same_tag=True
        )
        for gi, pi in boundary_pairs:
            g = g_spans[gi]
            p = p_spans[pi]
            matched_g.add(gi)
            matched_p.add(pi)
            counts["boundary_error"] += 1
            boundary_by_label[g[0]] += 1

            g_len = g[2] - g[1]
            p_len = p[2] - p[1]
            if p_len < g_len:
                subtype = "shorter"
            elif p_len > g_len:
                subtype = "longer"
            else:
                subtype = "shifted"
            boundary_subtypes[subtype] += 1

            if len(examples["boundary_error"]) < max_examples_per_type:
                examples["boundary_error"].append(
                    {
                        "sent_idx": sent_idx,
                        "tag": g[0],
                        "subtype": subtype,
                        "gold_text": _span_text(tokens, g[1], g[2]),
                        "pred_text": _span_text(tokens, p[1], p[2]),
                        "sentence": " ".join(tokens),
                    }
                )

        rem_g = [gi for gi in range(len(g_spans)) if gi not in matched_g]
        rem_p = [pi for pi in range(len(p_spans)) if pi not in matched_p]

        # 4. Boundary + Type Error (giao nhau nhưng vừa lệch ranh giới vừa sai nhãn)
        both_pairs = _greedy_match_overlapping(
            rem_g, rem_p, g_spans, p_spans, require_same_tag=False
        )
        for gi, pi in both_pairs:
            g = g_spans[gi]
            p = p_spans[pi]
            matched_g.add(gi)
            matched_p.add(pi)
            counts["boundary_and_type_error"] += 1
            type_confusions[(g[0], p[0])] += 1
            if len(examples["boundary_and_type_error"]) < max_examples_per_type:
                examples["boundary_and_type_error"].append(
                    {
                        "sent_idx": sent_idx,
                        "gold_tag": g[0],
                        "pred_tag": p[0],
                        "gold_text": _span_text(tokens, g[1], g[2]),
                        "pred_text": _span_text(tokens, p[1], p[2]),
                        "sentence": " ".join(tokens),
                    }
                )

        # 5. False Negative (Bỏ sót hoàn toàn) & False Positive / Hallucination (Bắt thừa hoàn toàn)
        for gi in range(len(g_spans)):
            if gi not in matched_g:
                g = g_spans[gi]
                counts["false_negative"] += 1
                fn_by_label[g[0]] += 1
                if len(examples["false_negative"]) < max_examples_per_type:
                    examples["false_negative"].append(
                        {
                            "sent_idx": sent_idx,
                            "tag": g[0],
                            "text": _span_text(tokens, g[1], g[2]),
                            "sentence": " ".join(tokens),
                        }
                    )

        for pi in range(len(p_spans)):
            if pi not in matched_p:
                p = p_spans[pi]
                counts["false_positive"] += 1
                fp_by_label[p[0]] += 1
                if len(examples["false_positive"]) < max_examples_per_type:
                    examples["false_positive"].append(
                        {
                            "sent_idx": sent_idx,
                            "tag": p[0],
                            "text": _span_text(tokens, p[1], p[2]),
                            "sentence": " ".join(tokens),
                        }
                    )

    total_span_errors = (
        counts["type_error"]
        + counts["boundary_error"]
        + counts["boundary_and_type_error"]
        + counts["false_negative"]
        + counts["false_positive"]
    )

    return {
        "counts": {
            "total_gold": counts["total_gold"],
            "total_pred": counts["total_pred"],
            "exact_match": counts["exact_match"],
            "type_error": counts["type_error"],
            "boundary_error": counts["boundary_error"],
            "boundary_and_type_error": counts["boundary_and_type_error"],
            "false_negative_omission": counts["false_negative"],
            "false_positive_hallucination": counts["false_positive"],
            "total_fp_strict": counts["total_pred"] - counts["exact_match"],
            "total_fn_strict": counts["total_gold"] - counts["exact_match"],
            "total_error_events": total_span_errors,
        },
        "boundary_subtypes": dict(boundary_subtypes),
        "type_confusions": [
            {"gold": g_tag, "pred": p_tag, "count": cnt}
            for (g_tag, p_tag), cnt in type_confusions.most_common()
        ],
        "boundary_by_label": dict(boundary_by_label.most_common()),
        "false_negative_by_label": dict(fn_by_label.most_common()),
        "false_positive_by_label": dict(fp_by_label.most_common()),
        "examples": dict(examples),
    }


def _strip_bio_prefix(tag: str) -> str:
    if tag.startswith(("B-", "I-")):
        return tag[2:]
    return tag


def compute_token_confusion_matrix(
    pred_sents: Sequence[Sequence[Tuple[str, str, str]]],
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Tính ma trận nhầm lẫn mức token (đã bỏ tiền tố B-/I-, giữ nhãn 'O')."""
    pair_counts: Counter[Tuple[str, str]] = Counter()
    observed = set()
    for sent in pred_sents:
        for _, g_tag, p_tag in sent:
            g_clean = _strip_bio_prefix(str(g_tag))
            p_clean = _strip_bio_prefix(str(p_tag))
            pair_counts[(g_clean, p_clean)] += 1
            observed.add(g_clean)
            observed.add(p_clean)

    if labels is not None:
        label_list = [str(l) for l in labels]
        for lbl in sorted(observed):
            if lbl not in label_list:
                label_list.append(lbl)
    else:
        non_o = sorted(l for l in observed if l != "O")
        label_list = non_o + (["O"] if "O" in observed else [])

    idx_map = {lbl: i for i, lbl in enumerate(label_list)}
    n = len(label_list)
    matrix = [[0] * n for _ in range(n)]
    for (g_lbl, p_lbl), cnt in pair_counts.items():
        matrix[idx_map[g_lbl]][idx_map[p_lbl]] = int(cnt)

    return {"labels": label_list, "matrix": matrix}


def build_sentence_error_records(
    pred_sents: Sequence[Sequence[Tuple[str, str, str]]],
) -> List[Dict[str, Any]]:
    """Tạo danh sách từng câu gồm Câu gốc, Gold/Pred BIO, Gold/Pred Entities và phân loại tốt/xấu."""
    all_true = [[item[1] for item in sent] for sent in pred_sents]
    all_pred = [[item[2] for item in sent] for sent in pred_sents]

    gold_entities = Entities(all_true, scheme=IOB2, suffix=False).entities
    pred_entities = Entities(all_pred, scheme=IOB2, suffix=False).entities

    records: List[Dict[str, Any]] = []
    for sent_idx, (sent, g_ents, p_ents) in enumerate(
        zip(pred_sents, gold_entities, pred_entities)
    ):
        tokens = [item[0] for item in sent]
        gold_bio = [item[1] for item in sent]
        pred_bio = [item[2] for item in sent]

        g_spans: List[Span] = [(e.tag, e.start, e.end) for e in g_ents]
        p_spans: List[Span] = [(e.tag, e.start, e.end) for e in p_ents]

        # Match spans to classify sentence-level errors
        p_lookup: Dict[Span, List[int]] = defaultdict(list)
        for pi, p in enumerate(p_spans):
            p_lookup[p].append(pi)
        matched_g, matched_p = set(), set()
        for gi, g in enumerate(g_spans):
            if p_lookup[g]:
                matched_g.add(gi)
                matched_p.add(p_lookup[g].pop(0))

        err_types: List[str] = []
        rem_g = [gi for gi in range(len(g_spans)) if gi not in matched_g]
        rem_p = [pi for pi in range(len(p_spans)) if pi not in matched_p]

        p_by_bounds: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for pi in rem_p:
            p_by_bounds[(p_spans[pi][1], p_spans[pi][2])].append(pi)
        for gi in rem_g:
            bounds = (g_spans[gi][1], g_spans[gi][2])
            if p_by_bounds[bounds]:
                matched_g.add(gi)
                matched_p.add(p_by_bounds[bounds].pop(0))
                if "type_error" not in err_types:
                    err_types.append("type_error")

        rem_g = [gi for gi in range(len(g_spans)) if gi not in matched_g]
        rem_p = [pi for pi in range(len(p_spans)) if pi not in matched_p]
        for gi, pi in _greedy_match_overlapping(rem_g, rem_p, g_spans, p_spans, require_same_tag=True):
            matched_g.add(gi)
            matched_p.add(pi)
            if "boundary_error" not in err_types:
                err_types.append("boundary_error")

        rem_g = [gi for gi in range(len(g_spans)) if gi not in matched_g]
        rem_p = [pi for pi in range(len(p_spans)) if pi not in matched_p]
        for gi, pi in _greedy_match_overlapping(rem_g, rem_p, g_spans, p_spans, require_same_tag=False):
            matched_g.add(gi)
            matched_p.add(pi)
            if "boundary_and_type_error" not in err_types:
                err_types.append("boundary_and_type_error")

        if any(gi not in matched_g for gi in range(len(g_spans))):
            err_types.append("false_negative")
        if any(pi not in matched_p for pi in range(len(p_spans))):
            err_types.append("false_positive")

        records.append(
            {
                "sent_idx": sent_idx,
                "status": "good" if not err_types else "bad",
                "error_types": err_types,
                "sentence": " ".join(tokens),
                "gold_bio": gold_bio,
                "pred_bio": pred_bio,
                "gold_entities": [
                    {"text": _span_text(tokens, e.start, e.end), "label": e.tag, "start": e.start, "end": e.end}
                    for e in g_ents
                ],
                "pred_entities": [
                    {"text": _span_text(tokens, e.start, e.end), "label": e.tag, "start": e.start, "end": e.end}
                    for e in p_ents
                ],
            }
        )
    return records


def run_error_analysis(
    pred_path: str | Path,
    train_path: Optional[str | Path] = None,
    lower_oov: bool = True,
    max_examples_per_type: int = 10,
) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline phân tích lỗi định lượng và OOV."""
    pred_sents = parse_prediction_file(str(pred_path))
    label_metrics = compute_per_label_metrics(pred_sents)
    span_errors = analyze_span_errors(pred_sents, max_examples_per_type=max_examples_per_type)

    oov_metrics: Optional[Dict[str, Any]] = None
    train_vocab_size: Optional[int] = None
    if train_path is not None and Path(train_path).exists():
        train_sents = read_conll(train_path)
        train_vocab: AbstractSet[str] = {
            tok.lower() if lower_oov else tok
            for toks, _ in train_sents
            for tok in toks
        }
        train_vocab_size = len(train_vocab)
        oov_metrics = compute_oov_metrics(pred_sents, train_vocab, lower=lower_oov)

    return {
        "pred_file": str(pred_path),
        "num_sentences": len(pred_sents),
        "label_metrics": label_metrics,
        "span_errors": span_errors,
        "train_vocab_size": train_vocab_size,
        "oov_metrics": oov_metrics,
    }


def format_markdown_report(result: Dict[str, Any]) -> str:
    """Xuất báo cáo định lượng dạng Markdown dễ đọc cho báo cáo/slides."""
    lines: List[str] = []
    lm = result["label_metrics"]
    micro = lm["micro"]
    se = result["span_errors"]
    c = se["counts"]

    lines.append("# Báo cáo Phân tích Lỗi Định lượng (Error Analysis)")
    lines.append("")
    lines.append(f"- **File dự đoán:** `{result['pred_file']}`")
    lines.append(f"- **Số câu:** {result['num_sentences']}")
    lines.append(
        f"- **Tổng quan (Strict IOB2):** Precision = {micro['precision']*100:.2f}%, "
        f"Recall = {micro['recall']*100:.2f}%, Micro-F1 = {micro['f1']*100:.2f}%, "
        f"Macro-F1 = {lm['macro_f1']*100:.2f}%"
    )
    lines.append("")

    # 1. Per-label F1
    lines.append("## 1. Kết quả chi tiết theo từng nhãn (10 nhãn PhoNER)")
    lines.append("")
    lines.append("| Nhãn | Gold | Pred | TP | FP | FN | Precision | Recall | F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    sorted_labels = sorted(
        lm["per_label"].items(),
        key=lambda kv: (-kv[1]["f1"], -kv[1]["gold_count"], kv[0]),
    )
    for label, m in sorted_labels:
        lines.append(
            f"| `{label}` | {m['gold_count']} | {m['pred_count']} | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['f1']*100:.2f}% |"
        )
    lines.append("")

    # 2. Error taxonomy
    lines.append("## 2. Phân loại lỗi ở mức Entity Span")
    lines.append("")
    total_err = max(1, c["total_error_events"])
    lines.append("| Loại lỗi | Số lượng | Tỉ lệ / Tổng lỗi | Ghi chú |")
    lines.append("|---|---:|---:|---|")
    rows = [
        ("Boundary Error (Đúng nhãn, lệch ranh giới)", c["boundary_error"], "Cắt cụt / bắt thừa ranh giới"),
        ("Type Error (Đúng ranh giới, nhầm nhãn)", c["type_error"], "VD: LOCATION ↔ ORGANIZATION"),
        ("Boundary + Type Error (Lệch cả 2)", c["boundary_and_type_error"], "Giao nhau nhưng khác cả nhãn & ranh giới"),
        ("False Positive / Hallucination (Bắt thừa)", c["false_positive_hallucination"], "Dự đoán thực thể không có trong Gold"),
        ("False Negative / Omission (Bỏ sót)", c["false_negative_omission"], "Bỏ sót hoàn toàn thực thể Gold"),
    ]
    for name, val, note in rows:
        lines.append(f"| {name} | {val} | {val / total_err * 100:.2f}% | {note} |")
    lines.append("")
    lines.append(
        f"- **Exact Match (TP):** {c['exact_match']} / {c['total_gold']} Gold "
        f"({c['exact_match'] / max(1, c['total_gold']) * 100:.2f}%)"
    )
    lines.append(
        f"- **Boundary Error chi tiết:** "
        + ", ".join(f"{k}: {v}" for k, v in se["boundary_subtypes"].items())
    )
    lines.append("")

    if se["type_confusions"]:
        lines.append("### Top cặp nhầm lẫn nhãn (Gold → Pred)")
        lines.append("")
        lines.append("| Gold | Pred | Số lượng |")
        lines.append("|---|---|---:|")
        for item in se["type_confusions"][:10]:
            lines.append(f"| `{item['gold']}` | `{item['pred']}` | {item['count']} |")
        lines.append("")

    # 3. OOV
    if result["oov_metrics"] is not None:
        oov = result["oov_metrics"]
        lines.append("## 3. Phân tích OOV (Out-of-Vocabulary)")
        lines.append("")
        lines.append(f"- **Tập từ vựng Train:** {result['train_vocab_size']} từ")
        lines.append(f"- **Tỉ lệ thực thể chứa OOV:** {oov['oov_entity_ratio']*100:.2f}%")
        lines.append("")
        lines.append("| Tập đánh giá | Gold | Pred | Precision | Recall | F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for label, key in [
            ("Toàn bộ tập Test", "overall"),
            ("In-Vocab (100% từ thuộc Train)", "in_vocab"),
            ("Chứa OOV (>= 1 từ ngoài Train)", "oov"),
        ]:
            m = oov[key]
            lines.append(
                f"| {label} | {m['gold_count']} | {m['pred_count']} | "
                f"{m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['f1']*100:.2f}% |"
            )
        lines.append("")

    return "\n".join(lines)


def print_console_report(result: Dict[str, Any]) -> None:
    lm = result["label_metrics"]
    micro = lm["micro"]
    se = result["span_errors"]
    c = se["counts"]

    print("=" * 88)
    print(f"PHÂN TÍCH LỖI ĐỊNH LƯỢNG: {result['pred_file']} ({result['num_sentences']} câu)")
    print("=" * 88)
    print(
        f"Overall Strict IOB2 -> P: {micro['precision']*100:.2f}% | "
        f"R: {micro['recall']*100:.2f}% | Micro-F1: {micro['f1']*100:.2f}% | "
        f"Macro-F1: {lm['macro_f1']*100:.2f}%"
    )

    print("\n--- 1. F1 CHI TIẾT THEO TỪNG NHÃN ---")
    print(
        f"{'Nhãn':<22} | {'Gold':>5} | {'Pred':>5} | {'TP':>4} | {'FP':>4} | {'FN':>4} | "
        f"{'P':>7} | {'R':>7} | {'F1':>7}"
    )
    print("-" * 88)
    sorted_labels = sorted(
        lm["per_label"].items(),
        key=lambda kv: (-kv[1]["f1"], -kv[1]["gold_count"], kv[0]),
    )
    for label, m in sorted_labels:
        print(
            f"{label:<22} | {m['gold_count']:>5} | {m['pred_count']:>5} | "
            f"{m['tp']:>4} | {m['fp']:>4} | {m['fn']:>4} | "
            f"{m['precision']*100:>6.2f}% | {m['recall']*100:>6.2f}% | {m['f1']*100:>6.2f}%"
        )

    print("\n--- 2. PHÂN LOẠI LỖI SPAN-LEVEL ---")
    total_err = max(1, c["total_error_events"])
    print(f"Tổng Gold spans: {c['total_gold']} | Tổng Pred spans: {c['total_pred']} | Exact Match (TP): {c['exact_match']}")
    print(f"Tổng số lỗi (error events): {c['total_error_events']}")
    print(f"  - Boundary Error (đúng nhãn, lệch ranh giới) : {c['boundary_error']:>4} ({c['boundary_error']/total_err*100:>5.2f}%)  subtypes={se['boundary_subtypes']}")
    print(f"  - Type Error (đúng ranh giới, nhầm nhãn)     : {c['type_error']:>4} ({c['type_error']/total_err*100:>5.2f}%)")
    print(f"  - Boundary + Type Error (lệch cả 2)          : {c['boundary_and_type_error']:>4} ({c['boundary_and_type_error']/total_err*100:>5.2f}%)")
    print(f"  - False Positive / Hallucination (bắt thừa)  : {c['false_positive_hallucination']:>4} ({c['false_positive_hallucination']/total_err*100:>5.2f}%)")
    print(f"  - False Negative / Omission (bỏ sót)         : {c['false_negative_omission']:>4} ({c['false_negative_omission']/total_err*100:>5.2f}%)")

    if se["type_confusions"]:
        print("\nTop nhầm lẫn nhãn (Gold -> Pred):")
        for item in se["type_confusions"][:8]:
            print(f"  {item['gold']} -> {item['pred']}: {item['count']}")

    if result["oov_metrics"] is not None:
        oov = result["oov_metrics"]
        print("\n--- 3. PHÂN TÍCH OOV ---")
        print(f"Từ vựng train: {result['train_vocab_size']} từ | Tỉ lệ thực thể OOV: {oov['oov_entity_ratio']*100:.2f}%")
        print(f"{'Tập đánh giá':<26} | {'Gold':>5} | {'Pred':>5} | {'P':>7} | {'R':>7} | {'F1':>7}")
        print("-" * 72)
        for label, key in [
            ("Toàn bộ tập Test", "overall"),
            ("Thực thể In-Vocab (100%)", "in_vocab"),
            ("Thực thể chứa OOV (>=1)", "oov"),
        ]:
            m = oov[key]
            print(
                f"{label:<26} | {m['gold_count']:>5} | {m['pred_count']:>5} | "
                f"{m['precision']*100:>6.2f}% | {m['recall']*100:>6.2f}% | {m['f1']*100:>6.2f}%"
            )
    print("=" * 88)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phân tích lỗi định lượng (Per-label F1, Boundary/Type/FP/FN, OOV) cho dự đoán NER."
    )
    parser.add_argument(
        "--pred",
        default="outputs/llm_predictions_gemini35_flash_lite_200.txt",
        help="File dự đoán định dạng Token \\t True_Tag \\t Pred_Tag",
    )
    parser.add_argument(
        "--train",
        default="data/processed/word/train.conll",
        help="File tập train CoNLL để tính OOV",
    )
    parser.add_argument(
        "--lower",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Chuẩn hóa lowercase khi kiểm tra từ OOV",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=10,
        help="Số ví dụ tối đa lưu cho mỗi loại lỗi trong JSON",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Đường dẫn lưu kết quả chi tiết dạng JSON",
    )
    parser.add_argument(
        "--md-out",
        default=None,
        help="Đường dẫn lưu báo cáo dạng Markdown",
    )
    args = parser.parse_args()

    pred_path = Path(args.pred)
    if not pred_path.exists():
        print(f"Lỗi: Không tìm thấy file dự đoán {pred_path}")
        return

    result = run_error_analysis(
        pred_path=pred_path,
        train_path=args.train,
        lower_oov=args.lower,
        max_examples_per_type=args.max_examples,
    )
    print_console_report(result)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Đã lưu JSON: {out_p}")

    if args.md_out:
        out_m = Path(args.md_out)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        with open(out_m, "w", encoding="utf-8") as f:
            f.write(format_markdown_report(result))
        print(f"Đã lưu Markdown: {out_m}")


if __name__ == "__main__":
    main()
