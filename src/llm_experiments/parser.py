from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple


def normalize_text(text: str) -> str:
    """Chuẩn hóa Unicode NFC và chuẩn hóa khoảng trắng."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize_for_ner(text: str) -> List[str]:
    """Tách từ kèm tách dấu câu ở biên (giữ nguyên mã ngày/chuyến bay/viết tắt như 31/7, 51B-142.48, N.H.N.)."""
    text = normalize_text(text)
    if not text:
        return []
    tokens: List[str] = []
    for chunk in text.split():
        while chunk and chunk[0] in '([{"\'“‘':
            tokens.append(chunk[0])
            chunk = chunk[1:]
        trailing: List[str] = []
        while chunk and (
            chunk[-1] in ')]},;:!?"\'”’'
            or (
                chunk[-1] == "."
                and len(chunk) > 1
                and not re.fullmatch(r"(?:[A-Za-zÀ-ỹ]\.){2,}", chunk)
            )
        ):
            trailing.append(chunk[-1])
            chunk = chunk[:-1]
        if chunk:
            tokens.append(chunk)
        tokens.extend(reversed(trailing))
    return tokens


def extract_json_from_text(raw_text: str) -> Optional[List[Dict[str, Any]]]:
    """
    Trích xuất mảng JSON từ phản hồi thô của LLM.
    Xử lý các trường hợp:
    - Bọc trong markdown ```json [...] ``` hoặc ``` [...] ```
    - Văn bản thừa giải thích trước và sau mảng JSON [...]
    - Chuỗi JSON bị lỗi cú pháp nhỏ (dấu phẩy thừa cuối cùng, v.v.)
    """
    if not raw_text:
        return []
    if isinstance(raw_text, list):
        return raw_text

    text = raw_text.strip()

    # 1. Bóc tách khối markdown code block nếu có
    code_block_match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    if code_block_match:
        text = code_block_match.group(1).strip()
    else:
        # 2. Tìm khối mảng [ ... ] đầu tiên và dài nhất
        array_match = re.search(r"(\[.*\])", text, re.DOTALL)
        if array_match:
            text = array_match.group(1).strip()

    # 3. Cố gắng parse trực tiếp bằng json.loads
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except Exception:
        pass

    # 4. Xử lý dấu phẩy thừa trước dấu đóng ngoặc (trailing comma): [..., ]
    cleaned = re.sub(r",\s*([\]}])", r"\1", text)
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except Exception:
        pass

    # 5. Fallback: Nếu không có mảng JSON hoàn chỉnh, bóc tách các entity objects lẻ tẻ {...}
    obj_matches = re.findall(r"(\{[^{}]*?\})", raw_text)
    if obj_matches:
        recovered = []
        for obj_str in obj_matches:
            try:
                obj = json.loads(obj_str)
                if isinstance(obj, dict):
                    recovered.append(obj)
            except Exception:
                pass
        if recovered:
            return recovered

    # 6. Fallback cho Reasoning Models (Nemotron, DeepSeek-R1):
    # Trích xuất từ các cấu trúc suy luận dạng:
    # - "Trần Thanh Linh" -> NAME
    # - "Bác sĩ" as JOB
    # - "Bệnh viện Chợ Rẫy": LOCATION
    reasoning_matches = re.findall(
        r"""["'“]([^"'“”]{1,60})["'“”]\s*(?:->|:|\bas\b)\s*([A-Za-z_]{3,})""",
        raw_text,
        re.IGNORECASE,
    )
    if not reasoning_matches:
        reasoning_matches = re.findall(
            r"""(?:[\-\*]|\d+\.)\s*["'“]?([^"'“”:\->\n\r]{1,50})["'“”]?\s*(?:->|:|\bas\b)\s*([A-Za-z_]{3,})""",
            raw_text,
            re.IGNORECASE,
        )

    if reasoning_matches:
        recovered = []
        valid_labels = {
            "PATIENT_ID", "NAME", "AGE", "GENDER", "JOB", "LOCATION",
            "ORGANIZATION", "SYMPTOM_AND_DISEASE", "DATE", "TRANSPORTATION",
            "ORGANISATION", "PER", "LOC", "ORG", "MISC"
        }
        for ent, lbl in reasoning_matches:
            lbl_upper = lbl.strip().upper()
            if lbl_upper in valid_labels:
                ent_clean = ent.strip()
                if ent_clean and not any(r.get("entity") == ent_clean for r in recovered):
                    recovered.append({"entity": ent_clean, "label": lbl_upper})
        if recovered:
            return recovered

    # 7. Fallback cuối cùng: Trả về mảng rỗng
    return []


def clean_extracted_entities(raw_entities: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Chuẩn hóa danh sách thực thể bóc tách từ LLM:
    - Tìm key biểu diễn thực thể (entity, text, name, ...)
    - Tìm key biểu diễn nhãn (label, type, tag, ...)
    - Bỏ prefix 'B-' hoặc 'I-' nếu LLM lỡ sinh vào.
    """
    cleaned: List[Dict[str, str]] = []
    entity_keys = ("entity", "text", "name", "value", "content")
    label_keys = ("label", "type", "tag", "category")

    for item in raw_entities:
        if not isinstance(item, dict):
            continue

        # Tìm trường entity
        ent_text = ""
        for k in entity_keys:
            if k in item and isinstance(item[k], str):
                ent_text = item[k].strip()
                break

        # Tìm trường label
        ent_label = ""
        for k in label_keys:
            if k in item and isinstance(item[k], str):
                ent_label = item[k].strip()
                break

        if not ent_text or not ent_label:
            continue

        # Chuẩn hóa nhãn (loại bỏ B- hoặc I- nếu có và viết hoa)
        ent_label = re.sub(r"^[BI]-", "", ent_label.strip()).upper()

        entry: Dict[str, str] = {
            "entity": normalize_text(ent_text),
            "label": ent_label,
        }
        ctx_text = item.get("context")
        if isinstance(ctx_text, str) and ctx_text.strip():
            entry["context"] = normalize_text(ctx_text)

        cleaned.append(entry)

    return cleaned


def _canonicalize_token(tok: str) -> str:
    """Thay thế dấu gạch dưới (từ ghép) bằng khoảng trắng và chuẩn hóa NFC."""
    return normalize_text(tok.replace("_", " ")).lower()


def _find_word_spans(
    token_canon: List[str],
    phrase: str,
    assigned: Optional[List[bool]] = None,
) -> List[Tuple[int, int]]:
    """Tìm tất cả span (start, end) trong token_canon khớp với phrase."""
    phrase_canon = normalize_text(phrase.replace("_", " ")).lower()
    if not phrase_canon:
        return []
    phrase_words = phrase_canon.split()
    m = len(phrase_words)
    if m == 0:
        return []

    spans: List[Tuple[int, int]] = []
    num_tokens = len(token_canon)
    for start_idx in range(num_tokens):
        accumulated_words: List[str] = []
        end_idx = start_idx
        while end_idx < num_tokens:
            if assigned is not None and assigned[end_idx]:
                break
            accumulated_words.extend(token_canon[end_idx].split())
            if accumulated_words == phrase_words:
                spans.append((start_idx, end_idx + 1))
                break
            elif len(accumulated_words) > m:
                break
            end_idx += 1

    if spans:
        return spans

    # Fallback: bỏ khoảng trắng để khớp dấu câu tách rời (VD: "24-7" -> ["24", "-", "7"])
    phrase_compact = "".join(phrase_words)
    if not phrase_compact:
        return []
    compact_len = len(phrase_compact)
    for start_idx in range(num_tokens):
        accumulated_compact = ""
        end_idx = start_idx
        while end_idx < num_tokens:
            if assigned is not None and assigned[end_idx]:
                break
            accumulated_compact += "".join(token_canon[end_idx].split())
            if accumulated_compact == phrase_compact:
                spans.append((start_idx, end_idx + 1))
                break
            elif len(accumulated_compact) > compact_len:
                break
            end_idx += 1

    return spans


def _score_candidate_span(
    token_canon: List[str],
    s: int,
    e: int,
    label: str,
) -> int:
    """Chấm điểm ngữ cảnh lân cận để phân giải thực thể trùng lặp (cùng số/từ nhưng khác nghĩa)."""
    num_tokens = len(token_canon)
    prev_word = token_canon[s - 1].split()[-1] if s > 0 else ""
    next_word = token_canon[e].split()[0] if e < num_tokens else ""
    score = 0

    if label == "AGE":
        if next_word in {"tuổi", "tháng", "ngày", "năm"} or prev_word == "tuổi":
            score += 10
        if prev_word in {"ngày", "tháng", "năm", "bn", "số", "ca", "mã", "tầng", "quận", "phường"}:
            score -= 10
        if next_word in {"người", "ca", "bệnh_nhân"}:
            score -= 10
    elif label == "PATIENT_ID":
        if prev_word in {"bn", "nhân", "bệnh", "số", "ca", "mã"}:
            score += 10
        if next_word in {"tuổi", "người", "ngày", "tháng"} or prev_word in {"ngày", "tháng", "tầng", "quận", "phường"}:
            score -= 10
    elif label == "DATE":
        if (
            prev_word in {"ngày", "tháng", "năm", "hôm", "từ", "đến", "vào", "sáng", "trưa", "chiều", "tối", "đêm", "mùng"}
            or next_word in {"tháng", "năm", "-", "/"}
        ):
            score += 10
        if next_word in {"tuổi", "người", "ca", "giờ", "h", "lần"} or prev_word in {"bn", "nhân", "số", "tầng", "quận", "phường", "lần"}:
            score -= 10
    elif label == "LOCATION":
        if prev_word in {"tầng", "quận", "phường", "xã", "thôn", "ấp", "tổ", "số", "ngõ", "hẻm", "đường", "phố", "khu", "cơ_sở", "tại", "ở", "đến"}:
            score += 10
        if next_word in {"tuổi", "người"}:
            score -= 10
    elif label == "TRANSPORTATION":
        if prev_word in {"chuyến", "bay", "xe", "tàu", "số", "hiệu", "biển", "ghế"}:
            score += 10

    return score


def entities_to_bio_tags(
    tokens: List[str],
    entities: List[Dict[str, str]],
) -> List[str]:
    """
    Ánh xạ danh sách thực thể (span) vào danh sách tokens gốc của câu để sinh ra nhãn BIO.

    Args:
        tokens: Danh sách token của câu gốc (từ file CoNLL).
        entities: Danh sách dict [{'entity': '...', 'label': '...'}].

    Returns:
        Danh sách nhãn BIO (chuẩn IOB2) có độ dài bằng chính xác len(tokens).
    """
    num_tokens = len(tokens)
    tags: List[str] = ["O"] * num_tokens
    if not tokens or not entities:
        return tags

    # Chuẩn bị danh sách token canonical để so khớp linh hoạt
    token_canon = [_canonicalize_token(t) for t in tokens]
    # Mảng đánh dấu token đã được gán nhãn hay chưa (để tránh overlap đè nhãn)
    assigned = [False] * num_tokens

    # Sắp xếp các entity dài hơn trước (ưu tiên match span dài trước)
    sorted_entities = sorted(
        entities,
        key=lambda x: len(x.get("entity", "")),
        reverse=True,
    )

    for item in sorted_entities:
        raw_entity = item.get("entity", "")
        label = item.get("label", "")
        if not raw_entity or not label or label == "O":
            continue

        candidates = _find_word_spans(token_canon, raw_entity, assigned=assigned)
        if not candidates:
            continue

        best_span = candidates[0]
        if len(candidates) > 1:
            matched_by_context = False
            raw_context = item.get("context", "")
            if raw_context:
                ctx_spans = _find_word_spans(token_canon, raw_context, assigned=None)
                for s, e in candidates:
                    if any(cs <= s and e <= ce for cs, ce in ctx_spans):
                        best_span = (s, e)
                        matched_by_context = True
                        break

            if not matched_by_context:
                best_span = max(
                    candidates,
                    key=lambda span: _score_candidate_span(token_canon, span[0], span[1], label),
                )

        s, e = best_span
        tags[s] = f"B-{label}"
        assigned[s] = True
        for i in range(s + 1, e):
            tags[i] = f"I-{label}"
            assigned[i] = True

    return tags


def parse_llm_response_to_bio(
    tokens: List[str],
    raw_llm_text: str,
) -> Tuple[List[str], List[Dict[str, str]]]:
    """
    Hàm tổng hợp trích xuất end-to-end:
    Nhận chuỗi thô từ LLM -> Trích xuất JSON -> Làm sạch -> Ánh xạ ra chuỗi BIO tags.

    Returns:
        (tags, cleaned_entities):
        - tags: List[str] chuẩn BIO độ dài = len(tokens)
        - cleaned_entities: List[Dict[str, str]] danh sách thực thể bóc tách được
    """
    raw_entities = extract_json_from_text(raw_llm_text)
    if not raw_entities:
        return (["O"] * len(tokens), [])

    cleaned_entities = clean_extracted_entities(raw_entities)
    tags = entities_to_bio_tags(tokens, cleaned_entities)
    return (tags, cleaned_entities)


def parse_batch_llm_response_to_bio(
    batch_tokens: List[List[str]],
    raw_llm_text: str,
) -> Dict[int, Tuple[List[str], List[Dict[str, str]]]]:
    """
    Trích xuất phản hồi mini-batch từ LLM dạng [{"id": 0, "entities": [...]}, ...]
    và ánh xạ về BIO tags cho từng câu theo đúng chỉ số id.
    """
    raw_items = extract_json_from_text(raw_llm_text)
    if not raw_items:
        return {}

    parsed: Dict[int, Tuple[List[str], List[Dict[str, str]]]] = {}
    num_sentences = len(batch_tokens)

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        if raw_id is None:
            continue
        try:
            idx = int(raw_id)
        except (TypeError, ValueError):
            continue

        if not (0 <= idx < num_sentences):
            continue

        raw_entities = item.get("entities", [])
        if not isinstance(raw_entities, list):
            continue

        cleaned_entities = clean_extracted_entities(raw_entities)
        tags = entities_to_bio_tags(batch_tokens[idx], cleaned_entities)
        parsed[idx] = (tags, cleaned_entities)

    return parsed
