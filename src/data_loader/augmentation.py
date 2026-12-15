from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

Sentence = Tuple[List[str], List[str]]

# Từ điển tiền tố / từ khóa nghề nghiệp phổ biến (word-level, lowercase)
JOB_LEXICON = frozenset({
    "bác_sĩ",
    "y_tá",
    "điều_dưỡng",
    "dược_sĩ",
    "kỹ_thuật_viên",
    "nhân_viên",
    "nhân_viên_y_tế",
    "công_nhân",
    "giáo_viên",
    "giảng_viên",
    "tài_xế",
    "lái_xe",
    "cán_bộ",
    "sinh_viên",
    "học_sinh",
    "du_học_sinh",
    "thực_tập_sinh",
    "tiểu_thương",
    "bảo_vệ",
    "kỹ_sư",
    "tiếp_viên",
    "phi_công",
    "nông_dân",
    "kinh_doanh",
    "buôn_bán",
    "chuyên_gia",
    "quản_lý",
    "giám_đốc",
    "kế_toán",
    "đầu_bếp",
    "phục_vụ",
    "tạp_vụ",
    "thợ",
    "làm_thuê",
    "tự_do",
    "nội_trợ",
    "hưu_trí",
    "bộ_đội",
    "công_an",
    "phóng_viên",
    "luật_sư",
    "kiến_trúc_sư",
    "lao_động",
    "thuyền_viên",
    "phiên_dịch",
    "hướng_dẫn_viên",
    "tình_nguyện_viên",
    "bán_hàng",
    "shipper",
    "y_sĩ",
})

# ~50 cụm nghề nghiệp chuẩn word-level (dạng list token) bổ sung cho Contextual Entity Replacement
JOB_REPLACEMENT_PHRASES: Tuple[Tuple[str, ...], ...] = (
    ("bác_sĩ",),
    ("y_tá",),
    ("điều_dưỡng",),
    ("dược_sĩ",),
    ("công_nhân",),
    ("nhân_viên", "y_tế"),
    ("nhân_viên", "kiểm_dịch"),
    ("nhân_viên", "văn_phòng"),
    ("nhân_viên", "bảo_vệ"),
    ("nhân_viên", "bán_hàng"),
    ("nhân_viên", "phục_vụ"),
    ("nhân_viên", "khách_sạn"),
    ("nhân_viên", "hàng_không"),
    ("nhân_viên", "ngân_hàng"),
    ("tài_xế",),
    ("tài_xế", "công_nghệ"),
    ("tài_xế", "taxi"),
    ("lái_xe", "đường_dài"),
    ("giáo_viên",),
    ("giáo_viên", "tiểu_học"),
    ("giảng_viên", "đại_học"),
    ("sinh_viên",),
    ("du_học_sinh",),
    ("học_sinh",),
    ("kỹ_sư",),
    ("kỹ_sư", "xây_dựng"),
    ("kỹ_thuật_viên",),
    ("cán_bộ", "y_tế"),
    ("cán_bộ", "hải_quan"),
    ("tiếp_viên", "hàng_không"),
    ("phi_công",),
    ("thuyền_viên",),
    ("chuyên_gia",),
    ("chuyên_gia", "nước_ngoài"),
    ("tiểu_thương",),
    ("buôn_bán", "tự_do"),
    ("kinh_doanh", "tự_do"),
    ("lao_động", "tự_do"),
    ("nông_dân",),
    ("nội_trợ",),
    ("kế_toán",),
    ("đầu_bếp",),
    ("tạp_vụ",),
    ("bảo_vệ",),
    ("hướng_dẫn_viên", "du_lịch"),
    ("phiên_dịch_viên",),
    ("phóng_viên",),
    ("bộ_đội",),
    ("công_an",),
    ("tình_nguyện_viên",),
)

ORTH_FEAT_DIM = 5


def extract_orth_features(token: str) -> List[float]:
    """
    Trích xuất vector nhị phân 5-bit cho mỗi token:
    [is_title, is_upper, has_digit, has_underscore, in_job_lexicon]
    """
    if not token:
        return [0.0] * ORTH_FEAT_DIM
    low = token.lower()
    is_title = 1.0 if (token[0].isupper() and not token.isupper()) else 0.0
    is_upper = 1.0 if (any(c.isalpha() for c in token) and token.isupper()) else 0.0
    has_digit = 1.0 if any(c.isdigit() for c in token) else 0.0
    has_underscore = 1.0 if "_" in token else 0.0
    in_job = 1.0 if (low in JOB_LEXICON or any(part in JOB_LEXICON for part in low.split("_"))) else 0.0
    return [is_title, is_upper, has_digit, has_underscore, in_job]


def _extract_spans(tags: Sequence[str]) -> List[Tuple[str, int, int]]:
    """Trích xuất danh sách span IOB2 dạng (entity_type, start, end_exclusive)."""
    spans: List[Tuple[str, int, int]] = []
    cur_type: str | None = None
    cur_start = -1
    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if cur_type is not None:
                spans.append((cur_type, cur_start, i))
            cur_type = tag[2:]
            cur_start = i
        elif tag.startswith("I-"):
            ent = tag[2:]
            if cur_type != ent:
                if cur_type is not None:
                    spans.append((cur_type, cur_start, i))
                cur_type = ent
                cur_start = i
        else:
            if cur_type is not None:
                spans.append((cur_type, cur_start, i))
                cur_type = None
                cur_start = -1
    if cur_type is not None:
        spans.append((cur_type, cur_start, len(tags)))
    return spans


def oversample_rare_sentences(
    train_sents: Sequence[Sentence],
    rare_tags: Sequence[str] = ("JOB", "TRANSPORTATION", "NAME"),
    factor: int = 2,
    seed: int = 42,
) -> List[Sentence]:
    """
    Nhân bản có trọng số (factor >= 2) các câu chứa ít nhất một thực thể thuộc rare_tags.
    Giữ nguyên tất cả câu gốc và chỉ thêm (factor - 1) bản sao cho câu chứa nhãn hiếm.
    """
    if factor <= 1:
        return list(train_sents)
    rare_set = set(rare_tags)
    out: List[Sentence] = list(train_sents)
    extra: List[Sentence] = []
    for toks, tags in train_sents:
        if any(t[2:] in rare_set for t in tags if t.startswith(("B-", "I-"))):
            for _ in range(factor - 1):
                extra.append((list(toks), list(tags)))
    rng = random.Random(seed)
    rng.shuffle(extra)
    out.extend(extra)
    return out


def augment_contextual_entity_replacement(
    train_sents: Sequence[Sentence],
    target_tags: Sequence[str] = ("JOB", "TRANSPORTATION", "NAME"),
    factor: int = 2,
    seed: int = 42,
) -> List[Sentence]:
    """
    Tạo thêm (factor - 1) bản sao thay thế thực thể theo ngữ cảnh cho các câu chứa target_tags.
    Pool thực thể thay thế chỉ lấy từ chính train_sents (+ JOB_REPLACEMENT_PHRASES cho JOB),
    tuyệt đối không dùng dev/test để tránh rò rỉ dữ liệu.
    """
    if factor <= 1:
        return list(train_sents)

    target_set = set(target_tags)
    pools: Dict[str, List[Tuple[str, ...]]] = {t: [] for t in target_set}

    for toks, tags in train_sents:
        for ent_type, start, end in _extract_spans(tags):
            if ent_type in target_set:
                phrase = tuple(toks[start:end])
                if phrase:
                    pools[ent_type].append(phrase)

    if "JOB" in pools:
        pools["JOB"].extend(JOB_REPLACEMENT_PHRASES)

    # Khử trùng lặp theo thứ tự xuất hiện để tái lập deterministic
    for ent_type in list(pools.keys()):
        seen = set()
        dedup: List[Tuple[str, ...]] = []
        for p in pools[ent_type]:
            if p not in seen:
                seen.add(p)
                dedup.append(p)
        pools[ent_type] = dedup

    rng = random.Random(seed)
    out: List[Sentence] = list(train_sents)

    for toks, tags in train_sents:
        spans = _extract_spans(tags)
        if not any(ent in target_set for ent, _, _ in spans):
            continue

        for _ in range(factor - 1):
            new_toks: List[str] = []
            new_tags: List[str] = []
            cursor = 0
            for ent_type, start, end in spans:
                if start > cursor:
                    new_toks.extend(toks[cursor:start])
                    new_tags.extend(tags[cursor:start])
                if ent_type in target_set and len(pools[ent_type]) > 1:
                    orig = tuple(toks[start:end])
                    cand = rng.choice(pools[ent_type])
                    if cand == orig:
                        cand = rng.choice(pools[ent_type])
                    new_toks.extend(cand)
                    new_tags.append(f"B-{ent_type}")
                    if len(cand) > 1:
                        new_tags.extend([f"I-{ent_type}"] * (len(cand) - 1))
                else:
                    new_toks.extend(toks[start:end])
                    new_tags.extend(tags[start:end])
                cursor = end
            if cursor < len(toks):
                new_toks.extend(toks[cursor:])
                new_tags.extend(tags[cursor:])
            out.append((new_toks, new_tags))

    return out
