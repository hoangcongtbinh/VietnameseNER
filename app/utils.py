from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Bảng mã màu trực quan cho từng loại thực thể
TAG_COLORS: Dict[str, Dict[str, str]] = {
    # PhoNER_COVID19 tags
    "ORGANIZATION": {"bg": "rgba(59, 130, 246, 0.2)", "border": "#3b82f6", "text": "#60a5fa"},
    "LOCATION": {"bg": "rgba(34, 197, 94, 0.2)", "border": "#22c55e", "text": "#4ade80"},
    "PATIENT_ID": {"bg": "rgba(234, 179, 8, 0.2)", "border": "#eab308", "text": "#facc15"},
    "SYMPTOM_AND_DISEASE": {"bg": "rgba(239, 68, 68, 0.2)", "border": "#ef4444", "text": "#f87171"},
    "DATE": {"bg": "rgba(20, 184, 166, 0.2)", "border": "#14b8a6", "text": "#2dd4bf"},
    "AGE": {"bg": "rgba(249, 115, 22, 0.2)", "border": "#f97316", "text": "#fb923c"},
    "NAME": {"bg": "rgba(168, 85, 247, 0.2)", "border": "#a855f7", "text": "#c084fc"},
    "JOB": {"bg": "rgba(139, 92, 246, 0.2)", "border": "#8b5cf6", "text": "#a78bfa"},
    "TRANSPORTATION": {"bg": "rgba(6, 182, 212, 0.2)", "border": "#06b6d4", "text": "#38bdf8"},
    "GENDER": {"bg": "rgba(236, 72, 153, 0.2)", "border": "#ec4899", "text": "#f472b6"},
    # Standard VLSP tags
    "PER": {"bg": "rgba(168, 85, 247, 0.2)", "border": "#a855f7", "text": "#c084fc"},
    "LOC": {"bg": "rgba(34, 197, 94, 0.2)", "border": "#22c55e", "text": "#4ade80"},
    "ORG": {"bg": "rgba(59, 130, 246, 0.2)", "border": "#3b82f6", "text": "#60a5fa"},
    "MISC": {"bg": "rgba(234, 179, 8, 0.2)", "border": "#eab308", "text": "#facc15"},
}

DEFAULT_COLOR = {"bg": "rgba(148, 163, 184, 0.2)", "border": "#94a3b8", "text": "#cbd5e1"}


def strip_indent(text: str) -> str:
    """Loại bỏ mọi khoảng trắng thụt đầu dòng để Markdown không bao giờ hiểu nhầm là khối code (<pre><code>)."""
    return "\n".join(line.strip() for line in text.strip().splitlines() if line.strip())


def _iob1_to_iob2(tags: Sequence[str]) -> List[str]:
    out: List[str] = []
    prev = "O"
    for t in tags:
        if t.startswith("I-") and (prev == "O" or prev[2:] != t[2:]):
            out.append("B-" + t[2:])
        else:
            out.append(t)
        prev = out[-1]
    return out


def read_conll_light(path: str | Path, to_iob2: bool = True) -> List[Tuple[List[str], List[str]]]:
    """Đọc file CoNLL thuần Python (không kéo theo import torch) để khởi động UI tức thì."""
    sentences: List[Tuple[List[str], List[str]]] = []
    tokens: List[str] = []
    tags: List[str] = []

    def flush() -> None:
        nonlocal tokens, tags
        if tokens:
            processed = _iob1_to_iob2(tags) if to_iob2 else list(tags)
            sentences.append((tokens, processed))
        tokens, tags = [], []

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("-DOCSTART-"):
                flush()
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            tokens.append(parts[0])
            tags.append(parts[-1])
    flush()
    return sentences


def normalize_lookup_key(text: str) -> str:
    """Chuẩn hóa câu về dạng plain text không underscore để tra cứu O(1) từ file JSON/TSV."""
    return " ".join(text.replace("_", " ").split()).strip()


def load_tsv_predictions_index(path: str | Path) -> Dict[str, Tuple[List[str], List[str]]]:
    """Đọc file test_pred.tsv (token\tgold\tpred) và lập chỉ mục theo câu plain text."""
    index: Dict[str, Tuple[List[str], List[str]]] = {}
    p = Path(path)
    if not p.exists():
        return index

    tokens: List[str] = []
    preds: List[str] = []

    def flush() -> None:
        nonlocal tokens, preds
        if tokens:
            key = normalize_lookup_key(" ".join(tokens))
            index[key] = (tokens, _iob1_to_iob2(preds))
        tokens, preds = [], []

    with open(p, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if not line.strip():
                flush()
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                tokens.append(parts[0])
                preds.append(parts[2])
    flush()
    return index


def load_llm_json_predictions_index(path: str | Path) -> Dict[str, Tuple[List[str], List[str]]]:
    """Đọc file *_full_sentences.json của LLM và lập chỉ mục theo câu plain text."""
    index: Dict[str, Tuple[List[str], List[str]]] = {}
    p = Path(path)
    if not p.exists():
        return index

    with open(p, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        return index

    for rec in records:
        sent = rec.get("sentence", "")
        pred_bio = rec.get("pred_bio")
        if not sent or not isinstance(pred_bio, list):
            continue
        tokens = sent.split()
        if len(tokens) != len(pred_bio):
            n = min(len(tokens), len(pred_bio))
            tokens = tokens[:n]
            pred_bio = pred_bio[:n]
        key = normalize_lookup_key(sent)
        index[key] = (tokens, _iob1_to_iob2(pred_bio))
    return index


RANDOM_GROUP_OPTIONS: Dict[str, str] = {
    "all": "🌐 Tất cả câu có thực thể",
    "phobert_wins_bilstm": "🏆 PhoBERT thắng BiLSTM",
    "phobert_wins_all": "👑 Chỉ riêng PhoBERT đúng",
    "llm_wins_local": "🧠 Chỉ riêng LLM đúng",
    "llm_error_vs_phobert": "⚠️ LLM sai / đoán thừa (PhoBERT đúng)",
    "has_oov_entity": "🆕 Chứa thực thể OOV (từ mới)",
    "all_wrong_hard": "🔥 Câu khó (cả 3 mô hình đều sai)",
    "multi_entity_5plus": "🧩 Nhiều thực thể (≥ 5 thực thể)",
    "all_correct": "✅ Cả 3 mô hình đều đúng chuẩn",
    "tag:PATIENT_ID": "🏷️ Nhãn: PATIENT_ID (Mã bệnh nhân)",
    "tag:LOCATION": "🏷️ Nhãn: LOCATION (Địa điểm)",
    "tag:ORGANIZATION": "🏷️ Nhãn: ORGANIZATION (Tổ chức/Bệnh viện)",
    "tag:SYMPTOM_AND_DISEASE": "🏷️ Nhãn: SYMPTOM_AND_DISEASE (Triệu chứng/Bệnh)",
    "tag:DATE": "🏷️ Nhãn: DATE (Ngày tháng)",
    "tag:NAME": "🏷️ Nhãn: NAME (Tên riêng)",
    "tag:AGE": "🏷️ Nhãn: AGE (Độ tuổi)",
    "tag:JOB": "🏷️ Nhãn: JOB (Nghề nghiệp)",
    "tag:TRANSPORTATION": "🏷️ Nhãn: TRANSPORTATION (Phương tiện)",
    "tag:GENDER": "🏷️ Nhãn: GENDER (Giới tính)",
}


def build_sentence_groups(
    test_sentences: Sequence[Tuple[List[str], List[str]]],
    bilstm_index: Dict[str, Tuple[List[str], List[str]]],
    phobert_index: Dict[str, Tuple[List[str], List[str]]],
    llm_index: Dict[str, Tuple[List[str], List[str]]],
    train_vocab: Optional[set[str]] = None,
) -> Dict[str, List[int]]:
    """Phân nhóm chỉ số các câu test theo tình huống so sánh 3 mô hình và theo loại thực thể."""
    groups: Dict[str, List[int]] = {k: [] for k in RANDOM_GROUP_OPTIONS}
    vocab = train_vocab or set()

    for idx, (toks, gold) in enumerate(test_sentences):
        groups["all"].append(idx)
        key = normalize_lookup_key(" ".join(toks))

        bi_tags = bilstm_index.get(key, ([], []))[1]
        pho_tags = phobert_index.get(key, ([], []))[1]
        llm_tags = llm_index.get(key, ([], []))[1]

        bi_ok = bool(bi_tags) and (bi_tags == gold)
        pho_ok = bool(pho_tags) and (pho_tags == gold)
        llm_ok = bool(llm_tags) and (llm_tags == gold)

        if bi_ok and pho_ok and llm_ok:
            groups["all_correct"].append(idx)
        if pho_ok and not bi_ok:
            groups["phobert_wins_bilstm"].append(idx)
        if pho_ok and not bi_ok and not llm_ok:
            groups["phobert_wins_all"].append(idx)
        if llm_ok and not bi_ok and not pho_ok:
            groups["llm_wins_local"].append(idx)
        if pho_ok and not llm_ok:
            groups["llm_error_vs_phobert"].append(idx)
        if not bi_ok and not pho_ok and not llm_ok:
            groups["all_wrong_hard"].append(idx)

        if vocab and any(t != "O" and w.lower() not in vocab for w, t in zip(toks, gold)):
            groups["has_oov_entity"].append(idx)

        ent_types: set[str] = set()
        ent_count = 0
        for t in gold:
            if t.startswith("B-"):
                ent_count += 1
                ent_types.add(t[2:])
        if ent_count >= 5:
            groups["multi_entity_5plus"].append(idx)
        for et in ent_types:
            gk = f"tag:{et}"
            if gk in groups:
                groups[gk].append(idx)

    return groups


def get_color_for_tag(tag: str) -> Dict[str, str]:
    clean_tag = re.sub(r"^[BI]-", "", tag).upper()
    return TAG_COLORS.get(clean_tag, DEFAULT_COLOR)


def render_tokens_html_content(tokens: List[str], tags: List[str]) -> str:
    """
    Render các token kèm nhãn BIO thành chuỗi HTML highlight.
    Gộp các token liên tiếp cùng thực thể (B-TAG theo sau bởi I-TAG) thành 1 badge thống nhất.
    """
    if not tokens:
        return "<span style='color: #64748b; font-style: italic;'>Không có dữ liệu văn bản.</span>"

    html_parts: List[str] = []
    i = 0
    n = len(tokens)

    while i < n:
        tok = html.escape(tokens[i].replace("_", " "))
        tag = tags[i] if i < len(tags) else "O"

        if tag.startswith("B-"):
            label = tag[2:]
            color = get_color_for_tag(label)
            entity_tokens = [tok]

            # Gom các token I- liên tiếp
            j = i + 1
            while j < n and tags[j] == f"I-{label}":
                entity_tokens.append(html.escape(tokens[j].replace("_", " ")))
                j += 1

            entity_text = " ".join(entity_tokens)
            badge_html = (
                f"<span style='"
                f"display: inline-flex; align-items: center; margin: 3px 4px; padding: 3px 8px; "
                f"background: {color['bg']}; border: 1px solid {color['border']}; border-radius: 6px; "
                f"font-weight: 500; font-size: 0.95em; color: var(--ner-entity-text, #ffffff); vertical-align: middle;'>"
                f"{entity_text}"
                f"<span style='margin-left: 6px; font-size: 0.72em; padding: 2px 5px; "
                f"border-radius: 4px; background: {color['border']}; color: #ffffff; font-weight: 700; "
                f"text-transform: uppercase; letter-spacing: 0.5px;'>{label}</span>"
                f"</span>"
            )
            html_parts.append(badge_html)
            i = j
        elif tag.startswith("I-"):
            label = tag[2:]
            color = get_color_for_tag(label)
            badge_html = (
                f"<span style='"
                f"display: inline-flex; align-items: center; margin: 3px 4px; padding: 3px 8px; "
                f"background: {color['bg']}; border: 1px solid {color['border']}; border-radius: 6px; "
                f"font-weight: 500; font-size: 0.95em; color: var(--ner-entity-text, #ffffff); vertical-align: middle;'>"
                f"{tok}"
                f"<span style='margin-left: 6px; font-size: 0.72em; padding: 2px 5px; "
                f"border-radius: 4px; background: {color['border']}; color: #ffffff; font-weight: 700; "
                f"text-transform: uppercase;'>{label}</span>"
                f"</span>"
            )
            html_parts.append(badge_html)
            i += 1
        else:
            html_parts.append(f"<span style='color: var(--ner-text-primary, #e2e8f0); margin: 0 2px;'>{tok}</span>")
            i += 1

    return " ".join(html_parts)


def get_card_badge_and_body(
    latency_ms: Optional[float] = None,
    tokens: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
    error_message: Optional[str] = None,
    status_message: Optional[str] = None,
    status_badge: Optional[str] = None,
    loading_message: Optional[str] = None,
    loading_detail: Optional[str] = None,
    loading_badge: Optional[str] = None,
    loading_tone: str = "info",
    custom_badge: Optional[str] = None,
) -> Tuple[str, str]:
    """Tách riêng phần badge trạng thái và nội dung hiển thị trong body của thẻ."""
    if loading_message:
        badge_text = loading_badge if loading_badge else "Đang xử lý..."
        if loading_tone == "warning":
            badge_bg = "var(--ner-warn-badge-bg, rgba(245, 158, 11, 0.16))"
            badge_color = "var(--ner-warn-badge-text, #fbbf24)"
            badge_border = "var(--ner-warn-border, rgba(245, 158, 11, 0.4))"
            box_bg = "var(--ner-warn-bg, rgba(245, 158, 11, 0.08))"
            box_border = "var(--ner-warn-border, rgba(245, 158, 11, 0.35))"
            box_text = "var(--ner-warn-text, #fde68a)"
            detail_color = "var(--ner-warn-badge-text, #fcd34d)"
            spin_track = "rgba(245, 158, 11, 0.25)"
            spin_head = "var(--ner-warn-badge-text, #fbbf24)"
        else:
            badge_bg = "var(--ner-info-badge-bg, rgba(168, 85, 247, 0.18))"
            badge_color = "var(--ner-info-badge-text, #d8b4fe)"
            badge_border = "var(--ner-info-border, rgba(192, 132, 252, 0.4))"
            box_bg = "var(--ner-info-bg, rgba(168, 85, 247, 0.08))"
            box_border = "var(--ner-info-border, rgba(192, 132, 252, 0.35))"
            box_text = "var(--ner-info-text, #f3e8ff)"
            detail_color = "var(--ner-info-detail, #c4b5fd)"
            spin_track = "rgba(168, 85, 247, 0.25)"
            spin_head = "var(--ner-info-badge-text, #c084fc)"

        badge_spinner = (
            f'<span style="width: 11px; height: 11px; border: 2px solid {spin_track}; '
            f'border-top-color: {spin_head}; border-radius: 50%; display: inline-block; '
            f'margin-right: 7px; flex-shrink: 0; animation: ner-spin 0.85s linear infinite;"></span>'
        )
        badge_html = (
            f'<div style="display: inline-flex; align-items: center; font-size: 0.82rem; font-weight: 700; '
            f'padding: 4px 10px; border-radius: 9999px; background: {badge_bg}; '
            f'color: {badge_color}; border: 1px solid {badge_border}; white-space: nowrap;">'
            f'{badge_spinner}{html.escape(badge_text)}</div>'
        )
        body_spinner = (
            f'<span style="width: 18px; height: 18px; border: 2.5px solid {spin_track}; '
            f'border-top-color: {spin_head}; border-radius: 50%; display: inline-block; '
            f'flex-shrink: 0; margin-top: 2px; animation: ner-spin 0.85s linear infinite;"></span>'
        )
        detail_html = (
            f'<div style="font-size: 0.82rem; color: {detail_color}; margin-top: 5px; line-height: 1.5; opacity: 0.92;">'
            f'{html.escape(loading_detail)}</div>'
            if loading_detail
            else ""
        )
        body_content = (
            f'<div style="background: {box_bg}; border: 1px dashed {box_border}; '
            f'border-radius: 8px; padding: 14px 16px; color: {box_text}; font-size: 0.92rem; line-height: 1.55; '
            f'display: flex; align-items: flex-start; gap: 12px;">'
            f'{body_spinner}'
            f'<div><div style="font-weight: 600;">{html.escape(loading_message)}</div>{detail_html}</div>'
            f'</div>'
        )
    elif error_message:
        err_upper = error_message.upper()
        if "429" in err_upper or "RATE" in err_upper:
            badge_text = "⚠️ HTTP 429 (Rate Limit)"
        elif "403" in err_upper:
            badge_text = "⚠️ HTTP 403 (Forbidden)"
        elif "401" in err_upper:
            badge_text = "⚠️ HTTP 401 (Unauthorized)"
        elif "404" in err_upper:
            badge_text = "⚠️ HTTP 404 (Not Found)"
        elif "503" in err_upper or "HIGH DEMAND" in err_upper or "UNAVAILABLE" in err_upper:
            badge_text = "⚠️ HTTP 503 (Server Busy)"
        elif any(c in err_upper for c in ("500", "502", "504")):
            badge_text = "⚠️ HTTP 5xx (Server Error)"
        elif "TIMEOUT" in err_upper or "TIMED OUT" in err_upper:
            badge_text = "⏱️ Timeout (>45s)"
        elif "FINISH_REASON='LENGTH'" in err_upper or "FINISH_REASON: LENGTH" in err_upper or "CẠN TOKEN" in err_upper:
            badge_text = "⚠️ Cạn Token (finish_reason: length)"
        else:
            badge_text = "❌ Lỗi Gọi API"

        badge_html = (
            f'<div style="display: inline-flex; align-items: center; font-size: 0.82rem; font-weight: 700; '
            f'padding: 4px 10px; border-radius: 9999px; background: var(--ner-err-badge-bg, rgba(239, 68, 68, 0.15)); '
            f'color: var(--ner-err-badge-text, #f87171); border: 1px solid var(--ner-err-border, rgba(239, 68, 68, 0.35)); white-space: nowrap;">'
            f'{html.escape(badge_text)}</div>'
        )
        body_content = (
            f'<div style="background: var(--ner-err-bg, rgba(239, 68, 68, 0.1)); border: 1px solid var(--ner-err-border, rgba(239, 68, 68, 0.3)); '
            f'border-radius: 8px; padding: 14px 16px; color: var(--ner-err-text, #fca5a5); font-size: 0.9rem; line-height: 1.6;">'
            f'<b>Chi tiết phản hồi / Mã lỗi:</b><br>{html.escape(error_message)}</div>'
        )
    elif status_message:
        badge_text = status_badge if status_badge else "⏸️ Chưa khả dụng"
        badge_html = (
            f'<div style="display: inline-flex; align-items: center; font-size: 0.82rem; font-weight: 700; '
            f'padding: 4px 10px; border-radius: 9999px; background: var(--ner-warn-badge-bg, rgba(245, 158, 11, 0.15)); '
            f'color: var(--ner-warn-badge-text, #fbbf24); border: 1px solid var(--ner-warn-border, rgba(245, 158, 11, 0.35)); white-space: nowrap;">'
            f'{html.escape(badge_text)}</div>'
        )
        body_content = (
            f'<div style="background: var(--ner-warn-bg, rgba(245, 158, 11, 0.08)); border: 1px dashed var(--ner-warn-border, rgba(245, 158, 11, 0.3)); '
            f'border-radius: 8px; padding: 14px 16px; color: var(--ner-warn-text, #fde68a); font-size: 0.9rem; line-height: 1.6;">'
            f'{html.escape(status_message)}</div>'
        )
    else:
        if custom_badge:
            lat_text = html.escape(custom_badge)
        else:
            lat_text = f"⚡ {latency_ms:.1f} ms" if (latency_ms is not None and latency_ms >= 0) else "⚡ N/A"
        badge_html = (
            f'<div style="display: inline-flex; align-items: center; font-size: 0.82rem; font-weight: 700; '
            f'padding: 4px 10px; border-radius: 9999px; background: var(--ner-ok-badge-bg, rgba(16, 185, 129, 0.15)); '
            f'color: var(--ner-ok-badge-text, #34d399); border: 1px solid var(--ner-ok-badge-border, rgba(16, 185, 129, 0.35)); white-space: nowrap;">'
            f'{lat_text}</div>'
        )
        body_content = render_tokens_html_content(tokens or [], tags or [])

    return badge_html, body_content


def render_model_card(
    title: str,
    subtitle: str,
    title_color: str,
    latency_ms: Optional[float] = None,
    tokens: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
    error_message: Optional[str] = None,
    status_message: Optional[str] = None,
    status_badge: Optional[str] = None,
    loading_message: Optional[str] = None,
    loading_detail: Optional[str] = None,
    loading_badge: Optional[str] = None,
    loading_tone: str = "info",
    custom_badge: Optional[str] = None,
    **kwargs,
) -> str:
    """
    Render 1 thẻ mô hình nguyên khối, trung thực tuyệt đối.
    Mọi thẻ HTML đều được làm sạch khoảng trắng đầu dòng để tránh bị Markdown hiểu lầm là code block.
    """
    badge_html, body_content = get_card_badge_and_body(
        latency_ms=latency_ms,
        tokens=tokens,
        tags=tags,
        error_message=error_message,
        status_message=status_message,
        status_badge=status_badge,
        loading_message=loading_message,
        loading_detail=loading_detail,
        loading_badge=loading_badge,
        loading_tone=loading_tone,
        custom_badge=custom_badge,
    )

    card_html = (
        f'<div style="background: var(--ner-card-bg, #1e293b); border: 1px solid var(--ner-card-border, #334155); border-radius: 12px; '
        f'overflow: hidden; box-shadow: var(--ner-card-shadow, 0 4px 14px rgba(0, 0, 0, 0.25)); margin-bottom: 20px;">'
        f'<div style="display: flex; justify-content: space-between; align-items: center; '
        f'padding: 14px 18px; background: var(--ner-card-header-bg, linear-gradient(180deg, #1e293b 0%, #151e2e 100%)); '
        f'border-bottom: 1px solid var(--ner-card-border, #334155);">'
        f'<div>'
        f'<div style="font-size: 1.15rem; font-weight: 700; color: {title_color}; letter-spacing: 0.3px;">'
        f'{html.escape(title)}</div>'
        f'<div style="font-size: 0.8rem; color: var(--ner-text-secondary, #94a3b8); margin-top: 2px;">'
        f'{html.escape(subtitle)}</div>'
        f'</div>'
        f'{badge_html}'
        f'</div>'
        f'<div style="background: var(--ner-card-body-bg, #090e17); padding: 18px 20px; min-height: 140px; '
        f'line-height: 2.2; font-size: 1.02rem; color: var(--ner-text-primary, #f1f5f9); word-break: break-word;">'
        f'{body_content}'
        f'</div>'
        f'</div>'
    )
    return strip_indent(card_html)
