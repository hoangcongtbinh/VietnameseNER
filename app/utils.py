from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional, Tuple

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
                f"font-weight: 500; font-size: 0.95em; color: #ffffff; vertical-align: middle;'>"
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
                f"font-weight: 500; font-size: 0.95em; color: #ffffff; vertical-align: middle;'>"
                f"{tok}"
                f"<span style='margin-left: 6px; font-size: 0.72em; padding: 2px 5px; "
                f"border-radius: 4px; background: {color['border']}; color: #ffffff; font-weight: 700; "
                f"text-transform: uppercase;'>{label}</span>"
                f"</span>"
            )
            html_parts.append(badge_html)
            i += 1
        else:
            html_parts.append(f"<span style='color: #e2e8f0; margin: 0 2px;'>{tok}</span>")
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
) -> Tuple[str, str]:
    """Tách riêng phần badge trạng thái và nội dung hiển thị trong body của thẻ."""
    if loading_message:
        badge_text = loading_badge if loading_badge else "Đang xử lý..."
        if loading_tone == "warning":
            badge_bg = "rgba(245, 158, 11, 0.16)"
            badge_color = "#fbbf24"
            badge_border = "rgba(245, 158, 11, 0.4)"
            box_bg = "rgba(245, 158, 11, 0.08)"
            box_border = "rgba(245, 158, 11, 0.35)"
            box_text = "#fde68a"
            detail_color = "#fcd34d"
            spin_track = "rgba(251, 191, 36, 0.25)"
            spin_head = "#fbbf24"
        else:
            badge_bg = "rgba(168, 85, 247, 0.18)"
            badge_color = "#d8b4fe"
            badge_border = "rgba(192, 132, 252, 0.4)"
            box_bg = "rgba(168, 85, 247, 0.08)"
            box_border = "rgba(192, 132, 252, 0.35)"
            box_text = "#f3e8ff"
            detail_color = "#c4b5fd"
            spin_track = "rgba(192, 132, 252, 0.25)"
            spin_head = "#c084fc"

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
            f'padding: 4px 10px; border-radius: 9999px; background: rgba(239, 68, 68, 0.15); '
            f'color: #f87171; border: 1px solid rgba(239, 68, 68, 0.35); white-space: nowrap;">'
            f'{html.escape(badge_text)}</div>'
        )
        body_content = (
            f'<div style="background: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.3); '
            f'border-radius: 8px; padding: 14px 16px; color: #fca5a5; font-size: 0.9rem; line-height: 1.6;">'
            f'<b>Chi tiết phản hồi / Mã lỗi:</b><br>{html.escape(error_message)}</div>'
        )
    elif status_message:
        badge_text = status_badge if status_badge else "⏸️ Chưa khả dụng"
        badge_html = (
            f'<div style="display: inline-flex; align-items: center; font-size: 0.82rem; font-weight: 700; '
            f'padding: 4px 10px; border-radius: 9999px; background: rgba(245, 158, 11, 0.15); '
            f'color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); white-space: nowrap;">'
            f'{html.escape(badge_text)}</div>'
        )
        body_content = (
            f'<div style="background: rgba(245, 158, 11, 0.08); border: 1px dashed rgba(245, 158, 11, 0.3); '
            f'border-radius: 8px; padding: 14px 16px; color: #fde68a; font-size: 0.9rem; line-height: 1.6;">'
            f'{html.escape(status_message)}</div>'
        )
    else:
        lat_text = f"⚡ {latency_ms:.1f} ms" if (latency_ms is not None and latency_ms >= 0) else "⚡ N/A"
        badge_html = (
            f'<div style="display: inline-flex; align-items: center; font-size: 0.82rem; font-weight: 700; '
            f'padding: 4px 10px; border-radius: 9999px; background: rgba(16, 185, 129, 0.15); '
            f'color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); white-space: nowrap;">'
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
    )

    card_html = (
        f'<div style="background: #1e293b; border: 1px solid #334155; border-radius: 12px; '
        f'overflow: hidden; box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25); margin-bottom: 20px;">'
        f'<div style="display: flex; justify-content: space-between; align-items: center; '
        f'padding: 14px 18px; background: linear-gradient(180deg, #1e293b 0%, #151e2e 100%); '
        f'border-bottom: 1px solid #334155;">'
        f'<div>'
        f'<div style="font-size: 1.15rem; font-weight: 700; color: {title_color}; letter-spacing: 0.3px;">'
        f'{html.escape(title)}</div>'
        f'<div style="font-size: 0.8rem; color: #94a3b8; margin-top: 2px;">'
        f'{html.escape(subtitle)}</div>'
        f'</div>'
        f'{badge_html}'
        f'</div>'
        f'<div style="background: #090e17; padding: 18px 20px; min-height: 140px; '
        f'line-height: 2.2; font-size: 1.02rem; color: #f1f5f9; word-break: break-word;">'
        f'{body_content}'
        f'</div>'
        f'</div>'
    )
    return strip_indent(card_html)
