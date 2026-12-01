from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

PROMPTS_DIR = Path(__file__).parent


def load_prompt_config(prompt_name: str) -> Dict[str, Any]:
    """
    Tải file cấu hình prompt (.json) từ thư mục prompts/.
    prompt_name: tên file không cần đuôi .json, ví dụ 'phoner_few_shot', 'phoner_zero_shot', 'vlsp_few_shot'
    """
    path = PROMPTS_DIR / f"{prompt_name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file prompt: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_prompt_header(
    dataset: str = "phoner",
    shot_type: str = "few_shot",
) -> List[str]:
    """Tạo phần đầu prompt dùng chung (hướng dẫn hệ thống, mô tả nhiệm vụ và ví dụ)."""
    prompt_key = f"{dataset}_{shot_type}"
    cfg = load_prompt_config(prompt_key)

    lines: List[str] = []
    lines.append(f"### HƯỚNG DẪN HỆ THỐNG:\n{cfg['system_instruction']}\n")
    lines.append(f"### NHIỆM VỤ:\n{cfg['task_description']}\n")

    examples = cfg.get("examples", [])
    if examples:
        lines.append("### VÍ DỤ MINH HỌA:")
        for idx, ex in enumerate(examples, 1):
            lines.append(f"--- Ví dụ {idx} ---")
            lines.append(f"Văn bản: {ex['text']}")
            lines.append(f"Kết quả:\n{json.dumps(ex['entities'], ensure_ascii=False, indent=2)}\n")

    return lines


def build_ner_prompt(
    text: str,
    dataset: str = "phoner",
    shot_type: str = "few_shot",
) -> str:
    """
    Tạo nội dung prompt hoàn chỉnh để gửi tới LLM cho 1 câu đơn lẻ.

    Args:
        text: Câu văn bản tiếng Việt cần nhận diện thực thể (có thể là âm tiết hoặc từ ghép).
        dataset: 'phoner' (mặc định) hoặc 'vlsp'.
        shot_type: 'zero_shot' hoặc 'few_shot'.

    Returns:
        Chuỗi prompt đầy đủ sẵn sàng truyền vào API LLM.
    """
    lines = _build_prompt_header(dataset=dataset, shot_type=shot_type)
    lines.append("### CÂU CẦN XỬ LÝ:")
    lines.append(f"Văn bản: {text.strip()}")
    lines.append("Kết quả:")

    return "\n".join(lines)


def build_batch_ner_prompt(
    texts: List[str],
    dataset: str = "phoner",
    shot_type: str = "few_shot",
) -> str:
    """
    Tạo prompt xử lý theo lô (mini-batch) nhiều câu cùng lúc để giảm số request và tiết kiệm token.
    """
    lines = _build_prompt_header(dataset=dataset, shot_type=shot_type)
    lines.append("### DANH SÁCH CÁC CÂU CẦN XỬ LÝ (TRẢ VỀ MẢNG JSON THEO ĐÚNG ID):")
    lines.append(
        'Định dạng bắt buộc: [{"id": 0, "entities": [{"entity": "...", "label": "..."}]}, ...]. '
        f"Phải trả về ĐẦY ĐỦ tất cả các id từ 0 đến {len(texts) - 1}."
    )
    for idx, text in enumerate(texts):
        lines.append(f"[{idx}] {text.strip()}")
    lines.append("Kết quả JSON:")

    return "\n".join(lines)
