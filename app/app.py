from __future__ import annotations

import html
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from dotenv import load_dotenv

# Đảm bảo đường dẫn import tới thư mục gốc của project
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.utils import (
    RANDOM_GROUP_OPTIONS,
    TAG_COLORS,
    build_sentence_groups,
    get_card_badge_and_body,
    load_llm_json_predictions_index,
    load_tsv_predictions_index,
    normalize_lookup_key,
    read_conll_light,
    render_model_card,
    render_tokens_html_content,
    strip_indent,
)
from src.llm_experiments.parser import parse_llm_response_to_bio, tokenize_for_ner
from src.llm_experiments.prompts import build_ner_prompt
from src.llm_experiments.run_llm_eval import AVAILABLE_MODELS, DEFAULT_MODEL_ID

load_dotenv()

# Mô tả 10 nhãn thực thể chuẩn của bộ PhoNER-COVID19
TAG_DESCRIPTIONS: Dict[str, str] = {
    "ORGANIZATION": "Tổ chức, doanh nghiệp, cơ quan, trường học, bệnh viện",
    "LOCATION": "Địa điểm, tỉnh/thành phố, quận/huyện, quốc gia",
    "PATIENT_ID": "Mã định danh bệnh nhân (BNxxx, bệnh nhân số...)",
    "SYMPTOM_AND_DISEASE": "Triệu chứng y tế & Bệnh tật (COVID-19, sốt, ho...)",
    "DATE": "Mốc thời gian, ngày tháng năm",
    "AGE": "Độ tuổi của đối tượng",
    "NAME": "Tên riêng cá nhân, người",
    "JOB": "Nghề nghiệp, vị trí công tác",
    "TRANSPORTATION": "Phương tiện di chuyển, số hiệu chuyến xe/bay",
    "GENDER": "Giới tính (nam, nữ)",
}

# Cấu hình giao diện Streamlit: Bỏ sidebar, hiển thị full-width
st.set_page_config(
    page_title="Vietnamese NER | 3 Trường Phái Học Sâu",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "ui_theme_mode" not in st.session_state:
    st.session_state["ui_theme_mode"] = "auto"


def _resolve_is_light_theme() -> bool:
    mode = st.session_state.get("ui_theme_mode", "auto")
    if mode == "light":
        return True
    if mode == "dark":
        return False
    theme_ctx = getattr(getattr(st, "context", None), "theme", None)
    return getattr(theme_ctx, "type", None) == "light"


IS_LIGHT_THEME = _resolve_is_light_theme()

if IS_LIGHT_THEME:
    _THEME_VARS_CSS = """
        :root {
            --ner-header-bg: linear-gradient(135deg, #ffffff 0%, #eff6ff 55%, #f5f3ff 100%);
            --ner-header-border: #cbd5e1;
            --ner-header-shadow: 0 6px 18px -4px rgba(15, 23, 42, 0.08);
            --ner-title-gradient: linear-gradient(90deg, #0284c7, #4f46e5, #9333ea);
            --ner-subtitle: #475569;
            --ner-badge-uet-bg: rgba(2, 132, 199, 0.10);
            --ner-badge-uet-color: #0369a1;
            --ner-badge-uet-border: rgba(2, 132, 199, 0.28);
            --ner-badge-dl-bg: rgba(147, 51, 234, 0.10);
            --ner-badge-dl-color: #7e22ce;
            --ner-badge-dl-border: rgba(147, 51, 234, 0.28);
            --ner-badge-cmp-bg: rgba(22, 163, 74, 0.10);
            --ner-badge-cmp-color: #15803d;
            --ner-badge-cmp-border: rgba(22, 163, 74, 0.28);
            --ner-card-bg: #ffffff;
            --ner-card-header-bg: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
            --ner-card-body-bg: #ffffff;
            --ner-card-border: #cbd5e1;
            --ner-card-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
            --ner-surface-subtle: #f8fafc;
            --ner-status-bar-bg: #f8fafc;
            --ner-text-primary: #0f172a;
            --ner-text-secondary: #475569;
            --ner-entity-text: #0f172a;
            --ner-gt-bg: #f8fafc;
            --ner-gt-border: #94a3b8;
            --ner-gt-label: #0284c7;
            --ner-title-bilstm: #0284c7;
            --ner-title-phobert: #4f46e5;
            --ner-title-llm: #9333ea;
            --ner-warn-bg: rgba(245, 158, 11, 0.10);
            --ner-warn-border: rgba(217, 119, 6, 0.40);
            --ner-warn-text: #92400e;
            --ner-warn-badge-bg: rgba(245, 158, 11, 0.15);
            --ner-warn-badge-text: #b45309;
            --ner-err-bg: rgba(239, 68, 68, 0.08);
            --ner-err-border: rgba(220, 38, 38, 0.35);
            --ner-err-text: #991b1b;
            --ner-err-badge-bg: rgba(239, 68, 68, 0.12);
            --ner-err-badge-text: #b91c1c;
            --ner-info-bg: rgba(147, 51, 234, 0.08);
            --ner-info-border: rgba(147, 51, 234, 0.32);
            --ner-info-text: #581c87;
            --ner-info-detail: #6b21a8;
            --ner-info-badge-bg: rgba(147, 51, 234, 0.12);
            --ner-info-badge-text: #7e22ce;
            --ner-ok-badge-bg: rgba(16, 185, 129, 0.14);
            --ner-ok-badge-text: #047857;
            --ner-ok-badge-border: rgba(16, 185, 129, 0.40);
            --ner-loading-pill-bg: rgba(2, 132, 199, 0.10);
            --ner-loading-pill-text: #0369a1;
            --ner-loading-pill-border: rgba(2, 132, 199, 0.30);
        }
    """
else:
    _THEME_VARS_CSS = """
        :root {
            --ner-header-bg: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            --ner-header-border: #334155;
            --ner-header-shadow: 0 8px 20px -4px rgba(0, 0, 0, 0.4);
            --ner-title-gradient: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
            --ner-subtitle: #94a3b8;
            --ner-badge-uet-bg: rgba(56, 189, 248, 0.15);
            --ner-badge-uet-color: #38bdf8;
            --ner-badge-uet-border: rgba(56, 189, 248, 0.3);
            --ner-badge-dl-bg: rgba(168, 85, 247, 0.15);
            --ner-badge-dl-color: #c084fc;
            --ner-badge-dl-border: rgba(168, 85, 247, 0.3);
            --ner-badge-cmp-bg: rgba(34, 197, 94, 0.15);
            --ner-badge-cmp-color: #4ade80;
            --ner-badge-cmp-border: rgba(34, 197, 94, 0.3);
            --ner-card-bg: #1e293b;
            --ner-card-header-bg: linear-gradient(180deg, #1e293b 0%, #151e2e 100%);
            --ner-card-body-bg: #090e17;
            --ner-card-border: #334155;
            --ner-card-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
            --ner-surface-subtle: #0f172a;
            --ner-status-bar-bg: rgba(15, 23, 42, 0.85);
            --ner-text-primary: #e2e8f0;
            --ner-text-secondary: #94a3b8;
            --ner-entity-text: #ffffff;
            --ner-gt-bg: rgba(30, 41, 59, 0.7);
            --ner-gt-border: #475569;
            --ner-gt-label: #38bdf8;
            --ner-title-bilstm: #38bdf8;
            --ner-title-phobert: #818cf8;
            --ner-title-llm: #c084fc;
            --ner-warn-bg: rgba(245, 158, 11, 0.08);
            --ner-warn-border: rgba(245, 158, 11, 0.35);
            --ner-warn-text: #fde68a;
            --ner-warn-badge-bg: rgba(245, 158, 11, 0.15);
            --ner-warn-badge-text: #fbbf24;
            --ner-err-bg: rgba(239, 68, 68, 0.1);
            --ner-err-border: rgba(239, 68, 68, 0.35);
            --ner-err-text: #fca5a5;
            --ner-err-badge-bg: rgba(239, 68, 68, 0.15);
            --ner-err-badge-text: #f87171;
            --ner-info-bg: rgba(168, 85, 247, 0.08);
            --ner-info-border: rgba(192, 132, 252, 0.35);
            --ner-info-text: #f3e8ff;
            --ner-info-detail: #c4b5fd;
            --ner-info-badge-bg: rgba(168, 85, 247, 0.18);
            --ner-info-badge-text: #d8b4fe;
            --ner-ok-badge-bg: rgba(16, 185, 129, 0.15);
            --ner-ok-badge-text: #34d399;
            --ner-ok-badge-border: rgba(16, 185, 129, 0.35);
            --ner-loading-pill-bg: rgba(56, 189, 248, 0.12);
            --ner-loading-pill-text: #7dd3fc;
            --ner-loading-pill-border: rgba(56, 189, 248, 0.3);
        }
    """

# Custom CSS giao diện hiện đại (tự thích ứng Light/Dark mode) & ẩn triệt để sidebar panel
st.markdown(
    f"""
    <style>
        {_THEME_VARS_CSS}

        /* Ẩn hoàn toàn sidebar và nút điều khiển mở sidebar */
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        section[data-testid="stSidebar"] {{
            display: none !important;
        }}

        .main-header {{
            background: var(--ner-header-bg);
            border: 1px solid var(--ner-header-border);
            padding: 24px;
            border-radius: 14px;
            margin-bottom: 20px;
            box-shadow: var(--ner-header-shadow);
        }}
        .header-title {{
            font-size: 2.1rem;
            font-weight: 800;
            background: var(--ner-title-gradient);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }}
        .header-subtitle {{
            color: var(--ner-subtitle);
            font-size: 1.0rem;
            margin: 0;
        }}
        .badge-tag {{
            display: inline-block;
            padding: 3px 10px;
            font-size: 0.78rem;
            font-weight: 600;
            border-radius: 9999px;
            margin-right: 6px;
        }}
        .badge-uet {{
            background: var(--ner-badge-uet-bg);
            color: var(--ner-badge-uet-color);
            border: 1px solid var(--ner-badge-uet-border);
        }}
        .badge-dl {{
            background: var(--ner-badge-dl-bg);
            color: var(--ner-badge-dl-color);
            border: 1px solid var(--ner-badge-dl-border);
        }}
        .badge-cmp {{
            background: var(--ner-badge-cmp-bg);
            color: var(--ner-badge-cmp-color);
            border: 1px solid var(--ner-badge-cmp-border);
        }}
        .tag-legend-card {{
            background: var(--ner-card-bg);
            border: 1px solid var(--ner-card-border);
            border-radius: 12px;
            padding: 20px 24px;
            margin-top: 24px;
            margin-bottom: 24px;
            box-shadow: var(--ner-card-shadow);
        }}
        @keyframes ner-spin {{
            0% {{ transform: rotate(0deg); }}
            100% {{ transform: rotate(360deg); }}
        }}
        /* Không làm mờ các phần tử tĩnh bên dưới (bảng chú thích, bảng so sánh) trong lúc chờ LLM phản hồi */
        [data-stale="true"] {{
            opacity: 1 !important;
            transition: none !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def _find_bilstm_checkpoint() -> Optional[Path]:
    search_paths = [
        ROOT_DIR / "checkpoints" / "bilstm_crf" / "best.pt",
        ROOT_DIR / "checkpoints" / "bilstm_crf" / "best_model.pt",
        ROOT_DIR / "checkpoints" / "test_run" / "best.pt",
    ]
    for p in search_paths:
        if p.exists():
            return p
    for pattern in ("bilstm*/**/*.pt", "test_run/**/*.pt"):
        candidates = sorted((ROOT_DIR / "checkpoints").glob(pattern))
        if candidates:
            return candidates[0]
    return None


def _find_phobert_checkpoint() -> Optional[Path]:
    search_paths = [
        ROOT_DIR / "checkpoints" / "phobert" / "best.pt",
        ROOT_DIR / "checkpoints" / "phobert" / "best_model.pt",
    ]
    for p in search_paths:
        if p.exists():
            return p
    for pattern in ("phobert/*.pt", "phobert*/**/*.pt"):
        candidates = sorted((ROOT_DIR / "checkpoints").glob(pattern))
        if candidates:
            return candidates[0]
    return None


class LocalModelLoader:
    """Nạp song song BiLSTM-CRF và PhoBERT-CRF ở luồng nền để UI hiển thị tức thì."""

    def __init__(self) -> None:
        self.bilstm_model: Optional[Any] = None
        self.bilstm_status: str = "Đang nạp checkpoint BiLSTM-CRF..."
        self.bilstm_done = threading.Event()

        self.phobert_model: Optional[Any] = None
        self.phobert_status: str = "Đang nạp checkpoint PhoBERT-CRF..."
        self.phobert_done = threading.Event()

        self.all_done = threading.Event()
        self.started_at: float = time.perf_counter()
        self.finished_at: Optional[float] = None

        self._thread = threading.Thread(
            target=self._load_all,
            name="ner-local-model-loader",
            daemon=True,
        )
        self._thread.start()

    @property
    def is_ready(self) -> bool:
        return self.all_done.is_set()

    @property
    def elapsed_sec(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.perf_counter()
        return max(0.0, end - self.started_at)

    def _load_bilstm(self) -> None:
        ckpt_path = _find_bilstm_checkpoint()
        if ckpt_path is None:
            self.bilstm_status = "Chưa tìm thấy file weights (.pt) trong checkpoints/bilstm_crf/"
            self.bilstm_done.set()
            return
        try:
            from src.models.bilstm_crf.inference import BiLSTMCRFPredictor

            self.bilstm_model = BiLSTMCRFPredictor(checkpoint_path=ckpt_path)
            self.bilstm_status = str(ckpt_path.relative_to(ROOT_DIR))
        except Exception as e:
            self.bilstm_model = None
            self.bilstm_status = f"Lỗi khi nạp checkpoint: {e}"
        finally:
            self.bilstm_done.set()

    def _load_phobert(self) -> None:
        ckpt_path = _find_phobert_checkpoint()
        if ckpt_path is None:
            self.phobert_status = "Chưa tìm thấy file weights (.pt) trong checkpoints/phobert/"
            self.phobert_done.set()
            return
        try:
            from src.models.pretrained.transformer_ner import TransformerNERPredictor

            self.phobert_model = TransformerNERPredictor(checkpoint_path=ckpt_path)
            self.phobert_status = str(ckpt_path.relative_to(ROOT_DIR))
        except Exception as e:
            self.phobert_model = None
            self.phobert_status = f"Lỗi khi nạp checkpoint: {e}"
        finally:
            self.phobert_done.set()

    def _load_all(self) -> None:
        self._load_bilstm()
        self._load_phobert()
        self.finished_at = time.perf_counter()
        self.all_done.set()

    def wait_bilstm(self) -> Tuple[Optional[Any], str]:
        self.bilstm_done.wait()
        return self.bilstm_model, self.bilstm_status

    def wait_phobert(self) -> Tuple[Optional[Any], str]:
        self.phobert_done.wait()
        return self.phobert_model, self.phobert_status


@st.cache_resource
def get_model_loader() -> LocalModelLoader:
    """Singleton loader chạy nền duy nhất cho cả tiến trình Streamlit."""
    return LocalModelLoader()


@st.cache_data
def load_test_sentences() -> List[Tuple[List[str], List[str]]]:
    """Tải và lọc các câu có chứa thực thể trong tập test.conll (thuần Python, không kéo torch)."""
    test_path = ROOT_DIR / "data" / "processed" / "word" / "test.conll"
    if not test_path.exists():
        test_path = ROOT_DIR / "data" / "processed" / "syllable" / "test.conll"
    if not test_path.exists():
        return []
    sents = read_conll_light(test_path)
    with_entities = [s for s in sents if any(t != "O" for t in s[1])]
    return with_entities if with_entities else sents


@st.cache_data
def get_precomputed_bilstm_index() -> Dict[str, Tuple[List[str], List[str]]]:
    return load_tsv_predictions_index(ROOT_DIR / "checkpoints" / "bilstm_crf" / "test_pred.tsv")


@st.cache_data
def get_precomputed_phobert_index() -> Dict[str, Tuple[List[str], List[str]]]:
    return load_tsv_predictions_index(ROOT_DIR / "checkpoints" / "phobert" / "test_pred.tsv")


@st.cache_data
def get_precomputed_llm_index(shot_type: str) -> Dict[str, Tuple[List[str], List[str]]]:
    fname = (
        "llm_predictions_gemini35_flash_lite_zeroshot_full_sentences.json"
        if shot_type == "zero_shot"
        else "llm_predictions_gemini35_flash_lite_fewshot_full_sentences.json"
    )
    return load_llm_json_predictions_index(ROOT_DIR / "outputs" / fname)


@st.cache_data
def load_train_vocab() -> set[str]:
    """Đọc tập từ vựng train (thuần Python) để xác định các câu chứa thực thể OOV."""
    train_path = ROOT_DIR / "data" / "processed" / "word" / "train.conll"
    if not train_path.exists():
        train_path = ROOT_DIR / "data" / "processed" / "syllable" / "train.conll"
    if not train_path.exists():
        return set()
    train_sents = read_conll_light(train_path)
    return {w.lower() for toks, _ in train_sents for w in toks}


@st.cache_data
def get_sentence_groups(shot_type: str) -> Dict[str, List[int]]:
    """Phân nhóm câu test theo tình huống so sánh 3 mô hình và theo loại thực thể (lazy-cached)."""
    sents = load_test_sentences()
    return build_sentence_groups(
        test_sentences=sents,
        bilstm_index=get_precomputed_bilstm_index(),
        phobert_index=get_precomputed_phobert_index(),
        llm_index=get_precomputed_llm_index(shot_type),
        train_vocab=load_train_vocab(),
    )


# Khởi tạo state mặc định cho cấu hình mô hình LLM, chiến lược prompting và chế độ chạy
if "selected_model_id" not in st.session_state:
    st.session_state["selected_model_id"] = DEFAULT_MODEL_ID

if "shot_type" not in st.session_state:
    st.session_state["shot_type"] = "few_shot"

if "inference_mode" not in st.session_state:
    st.session_state["inference_mode"] = "live"

if "random_group" not in st.session_state:
    st.session_state["random_group"] = "all"

# Kích hoạt nạp ngầm 2 mô hình local song song với việc vẽ giao diện
model_loader = get_model_loader()


# Lấy cấu hình đang hoạt động
selected_model_id = st.session_state["selected_model_id"]
shot_type = st.session_state["shot_type"]
model_info = AVAILABLE_MODELS.get(selected_model_id, AVAILABLE_MODELS[DEFAULT_MODEL_ID])
provider = model_info["provider"]
model_name = selected_model_id
api_key_env_var = model_info["api_key_env"]

# API Key chỉ nạp trực tiếp từ file .env
api_key = os.getenv(api_key_env_var, "")

# Banner tiêu đề chính
st.markdown(
    """
    <div class="main-header">
        <div style="margin-bottom: 8px;">
            <span class="badge-tag badge-uet">VNU - UET</span>
            <span class="badge-tag badge-dl">Môn Học Sâu</span>
            <span class="badge-tag badge-cmp">
                So Sánh 3 Trường Phái NER
            </span>
        </div>
        <div class="header-title">VIETNAMESE NER BENCHMARK & DEMO</div>
        <p class="header-subtitle">
            Hệ thống so sánh trực tiếp Side-by-Side: <b>BiLSTM-CRF (From Scratch)</b> vs. <b>PhoBERT (Pretrained)</b> vs. <b>LLM (In-Context Learning)</b>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


def _render_loader_status_bar(loader: LocalModelLoader) -> None:
    def _pill(name: str, done: bool, model_obj: Any, status_text: str) -> str:
        if not done:
            spin = (
                '<span style="width: 10px; height: 10px; border: 2px solid var(--ner-loading-pill-border); '
                'border-top-color: var(--ner-loading-pill-text); border-radius: 50%; display: inline-block; '
                'margin-right: 6px; animation: ner-spin 0.85s linear infinite;"></span>'
            )
            return (
                f'<span style="display: inline-flex; align-items: center; padding: 3px 10px; '
                f'border-radius: 9999px; font-size: 0.78rem; font-weight: 600; '
                f'background: var(--ner-loading-pill-bg); color: var(--ner-loading-pill-text); '
                f'border: 1px solid var(--ner-loading-pill-border);">'
                f'{spin}{name}: Đang nạp...</span>'
            )
        if model_obj is not None:
            return (
                f'<span style="display: inline-flex; align-items: center; padding: 3px 10px; '
                f'border-radius: 9999px; font-size: 0.78rem; font-weight: 600; '
                f'background: var(--ner-ok-badge-bg); color: var(--ner-ok-badge-text); '
                f'border: 1px solid var(--ner-ok-badge-border);">'
                f'🟢 {name}: Sẵn sàng ({html.escape(status_text)})</span>'
            )
        return (
            f'<span style="display: inline-flex; align-items: center; padding: 3px 10px; '
            f'border-radius: 9999px; font-size: 0.78rem; font-weight: 600; '
            f'background: var(--ner-warn-badge-bg); color: var(--ner-warn-badge-text); '
            f'border: 1px solid var(--ner-warn-border);">'
            f'🟡 {name}: {html.escape(status_text)}</span>'
        )

    bilstm_pill = _pill("BiLSTM-CRF", loader.bilstm_done.is_set(), loader.bilstm_model, loader.bilstm_status)
    phobert_pill = _pill("PhoBERT-CRF", loader.phobert_done.is_set(), loader.phobert_model, loader.phobert_status)
    elapsed_note = (
        f'<span style="font-size: 0.78rem; color: var(--ner-text-secondary); margin-left: auto;">'
        f'{"✅ Đã nạp xong trong " if loader.is_ready else "⏳ Đang nạp song song với UI • "}'
        f'{loader.elapsed_sec:.1f}s</span>'
    )
    bar_html = (
        f'<div style="display: flex; flex-wrap: wrap; align-items: center; gap: 8px; '
        f'padding: 8px 14px; margin-top: -10px; margin-bottom: 16px; border-radius: 10px; '
        f'background: var(--ner-status-bar-bg); border: 1px solid var(--ner-card-border);">'
        f'{bilstm_pill}{phobert_pill}{elapsed_note}'
        f'</div>'
    )
    st.markdown(strip_indent(bar_html), unsafe_allow_html=True)


if not model_loader.is_ready and hasattr(st, "fragment"):
    @st.fragment(run_every=1.5)
    def _live_loader_status_fragment() -> None:
        _render_loader_status_bar(model_loader)

    _live_loader_status_fragment()
else:
    _render_loader_status_bar(model_loader)

# Nạp dữ liệu test set
test_sentences = load_test_sentences()

# Quản lý State văn bản: Mặc định lấy câu tiêu biểu từ Test Bank để luôn có Ground-Truth ngay khi mở trang
if (
    "input_text" not in st.session_state
    or "ground_truth" not in st.session_state
    or st.session_state.get("ground_truth") is None
):
    if test_sentences:
        default_idx = 1 if len(test_sentences) > 1 else 0
        init_tokens, init_tags = test_sentences[default_idx]
        st.session_state["input_text"] = " ".join(init_tokens).replace("_", " ")
        st.session_state["ground_truth"] = (init_tokens, init_tags)
    else:
        st.session_state["input_text"] = (
            "Đồng thời , bệnh viện tiếp tục thực hiện các biện pháp phòng chống dịch bệnh COVID - 19 theo hướng dẫn của Bộ Y tế ."
        )
        st.session_state["ground_truth"] = None

if "has_run_comparison" not in st.session_state:
    st.session_state["has_run_comparison"] = False

if "bilstm_card_result" not in st.session_state:
    st.session_state["bilstm_card_result"] = None

if "phobert_card_result" not in st.session_state:
    st.session_state["phobert_card_result"] = None

if "llm_card_result" not in st.session_state:
    st.session_state["llm_card_result"] = None

# Đặt lại cache kết quả LLM nếu thay đổi cấu hình Model hoặc Prompting
current_cfg = (selected_model_id, shot_type)
if st.session_state.get("prev_model_cfg") != current_cfg:
    st.session_state["has_run_comparison"] = False
    st.session_state["bilstm_card_result"] = None
    st.session_state["phobert_card_result"] = None
    st.session_state["llm_card_result"] = None
    st.session_state["prev_model_cfg"] = current_cfg

def _pick_random_sentence(group_key: str) -> None:
    """Chọn ngẫu nhiên 1 câu theo nhóm đã chọn (tránh trùng câu đang hiển thị)."""
    if not test_sentences:
        return
    if group_key == "all":
        candidate_indices = list(range(len(test_sentences)))
    elif group_key.startswith("tag:"):
        target_tag = group_key[4:]
        candidate_indices = [
            i
            for i, (_, tags) in enumerate(test_sentences)
            if any(t == f"B-{target_tag}" for t in tags)
        ]
    else:
        groups = get_sentence_groups(shot_type)
        candidate_indices = groups.get(group_key) or list(range(len(test_sentences)))

    if not candidate_indices:
        candidate_indices = list(range(len(test_sentences)))

    cur_key = normalize_lookup_key(st.session_state.get("input_text", ""))
    if len(candidate_indices) > 1:
        filtered = [
            i
            for i in candidate_indices
            if normalize_lookup_key(" ".join(test_sentences[i][0])) != cur_key
        ]
        if filtered:
            candidate_indices = filtered

    picked_idx = random.choice(candidate_indices)
    tokens, tags = test_sentences[picked_idx]
    raw_sentence_text = " ".join(tokens).replace("_", " ")
    st.session_state["input_text"] = raw_sentence_text
    st.session_state["ground_truth"] = (tokens, tags)
    # Chế độ Live: không tự gọi API khi bấm Random; chế độ JSON: tự hiện kết quả ngay
    st.session_state["has_run_comparison"] = st.session_state.get("inference_mode") == "json"
    st.session_state["bilstm_card_result"] = None
    st.session_state["phobert_card_result"] = None
    st.session_state["llm_card_result"] = None
    st.rerun()


# Thanh điều khiển: Tiêu đề + Chọn nhóm Random + Nút Random + Nút Cài Đặt (Popover)
col_label, col_group, col_random, col_settings = st.columns(
    [4.0, 3.6, 1.2, 1.2], gap="small", vertical_alignment="bottom"
)
with col_label:
    st.markdown("##### 📝 Nhập câu văn bản tiếng Việt:")
with col_group:
    group_keys = list(RANDOM_GROUP_OPTIONS.keys())
    cur_group = st.session_state.get("random_group", "all")
    group_idx = group_keys.index(cur_group) if cur_group in group_keys else 0
    selected_random_group = st.selectbox(
        "Nhóm câu Random",
        label_visibility="collapsed",
        options=group_keys,
        index=group_idx,
        format_func=lambda k: RANDOM_GROUP_OPTIONS[k],
        key="main_random_group_select",
        help="Chọn nhóm câu muốn lấy khi bấm '🎲 Random' (theo tình huống so sánh 3 mô hình hoặc theo loại thực thể NER).",
    )
    if selected_random_group != st.session_state.get("random_group"):
        st.session_state["random_group"] = selected_random_group
with col_random:
    if st.button("🎲 Random", use_container_width=True, help="Lấy ngẫu nhiên 1 câu thuộc nhóm đang chọn từ test.conll"):
        _pick_random_sentence(st.session_state.get("random_group", "all"))
with col_settings:
    with st.popover("⚙️ Cài Đặt", use_container_width=True, help="Mở popup cài đặt mô hình LLM và chiến lược prompting"):
        st.markdown("#### ⚙️ Cài Đặt Mô Hình LLM")

        model_opts = list(AVAILABLE_MODELS.keys())
        model_idx = model_opts.index(selected_model_id) if selected_model_id in model_opts else 0

        chosen_model = st.selectbox(
            "🤖 Chọn Mô Hình LLM",
            options=model_opts,
            format_func=lambda m: AVAILABLE_MODELS[m]["label"],
            index=model_idx,
            key="pop_model_select",
        )

        chosen_info = AVAILABLE_MODELS[chosen_model]
        api_key_env_var = chosen_info["api_key_env"]
        env_key = os.getenv(api_key_env_var, "")

        if env_key:
            st.caption(f"🔑 API Key: Đã tự động nạp từ biến `{api_key_env_var}` trong file `.env`")
        else:
            st.caption(f"⚠️ Chưa tìm thấy biến `{api_key_env_var}` trong file `.env`")

        # Nút chuyển đổi phong cách segmented switch theo yêu cầu
        chosen_shot = st.segmented_control(
            "Chiến Lược Prompting",
            options=["few_shot", "zero_shot"],
            default=shot_type,
            format_func=lambda x: "Few-shot" if x == "few_shot" else "Zero-shot",
            selection_mode="single",
            required=True,
            key="pop_shot_segmented",
        )

        # Chế độ giao diện sáng / tối cho các thẻ hiển thị
        chosen_theme = st.segmented_control(
            "🎨 Giao Diện Thẻ",
            options=["auto", "light", "dark"],
            default=st.session_state.get("ui_theme_mode", "auto"),
            format_func=lambda x: {"auto": "Tự động", "light": "Sáng", "dark": "Tối"}[x],
            selection_mode="single",
            required=True,
            key="pop_theme_segmented",
        )

        st.markdown("---")
        st.markdown("##### 📦 Trạng Thái Các Mô Hình Local:")
        if not model_loader.bilstm_done.is_set():
            st.info(f"⏳ **BiLSTM-CRF:** {model_loader.bilstm_status}")
        elif model_loader.bilstm_model is not None:
            st.success(f"🟢 **BiLSTM-CRF:** Đã kết nối (`{model_loader.bilstm_status}`)")
        else:
            st.warning(f"🟡 **BiLSTM-CRF:** {model_loader.bilstm_status}")

        if not model_loader.phobert_done.is_set():
            st.info(f"⏳ **PhoBERT-CRF:** {model_loader.phobert_status}")
        elif model_loader.phobert_model is not None:
            st.success(f"🟢 **PhoBERT-CRF:** Đã kết nối (`{model_loader.phobert_status}`)")
        else:
            st.warning(f"🟡 **PhoBERT-CRF:** {model_loader.phobert_status}")

        # Cập nhật reactive khi thay đổi trong popover
        if chosen_model != st.session_state.get("selected_model_id"):
            st.session_state["selected_model_id"] = chosen_model
            st.session_state["llm_card_result"] = None
            st.rerun()

        if chosen_shot and chosen_shot != st.session_state.get("shot_type"):
            st.session_state["shot_type"] = chosen_shot
            st.session_state["llm_card_result"] = None
            st.rerun()

        if chosen_theme and chosen_theme != st.session_state.get("ui_theme_mode"):
            st.session_state["ui_theme_mode"] = chosen_theme
            st.rerun()

# Ô nhập văn bản người dùng (khóa khi đang ở chế độ JSON để đảm bảo câu luôn khớp tập test đã lưu)
is_json_mode = st.session_state.get("inference_mode", "live") == "json"
user_text = st.text_area(
    label="Văn bản đầu vào",
    label_visibility="collapsed",
    value=st.session_state["input_text"],
    height=85,
    disabled=is_json_mode,
    help=(
        "Đang khóa ở chế độ JSON — bấm '🎲 Random' để chọn câu từ 3.000 câu test đã lưu sẵn."
        if is_json_mode
        else None
    ),
)
if is_json_mode:
    st.caption("🔒 Chế độ JSON đang khóa ô nhập — bấm **🎲 Random** để đổi sang câu khác trong 3.000 câu test đã lưu sẵn.")

if user_text.strip() != st.session_state.get("prev_user_text"):
    st.session_state["has_run_comparison"] = False
    st.session_state["bilstm_card_result"] = None
    st.session_state["phobert_card_result"] = None
    st.session_state["llm_card_result"] = None
    st.session_state["prev_user_text"] = user_text.strip()

# Hiển thị Ground-Truth nếu câu hiện tại lấy từ Test Set
gt_data = st.session_state.get("ground_truth")
if gt_data is not None:
    gt_tokens, gt_tags = gt_data
    current_plain = " ".join(gt_tokens).replace("_", " ")
    if " ".join(user_text.split()) == " ".join(current_plain.split()):
        gt_html = render_tokens_html_content(gt_tokens, gt_tags)
        gt_box = (
            f'<div style="margin-top: -6px; margin-bottom: 16px; padding: 10px 14px; '
            f'background: var(--ner-gt-bg); border: 1px dashed var(--ner-gt-border); border-radius: 8px; line-height: 2.0;">'
            f'<span style="font-weight: 700; color: var(--ner-gt-label); font-size: 0.82rem; margin-right: 8px; text-transform: uppercase;">'
            f'🎯 Nhãn chuẩn (Ground-Truth):</span>{gt_html}</div>'
        )
        st.markdown(strip_indent(gt_box), unsafe_allow_html=True)

# Thanh hành động: Chuyển chế độ (Inference trực tiếp / Lấy từ JSON) + Nút kích hoạt so sánh
col_mode, col_run = st.columns([3.8, 6.2], gap="small", vertical_alignment="center")
with col_mode:
    chosen_mode = st.segmented_control(
        "Chế độ nguồn dữ liệu",
        label_visibility="collapsed",
        options=["live", "json"],
        default=st.session_state.get("inference_mode", "live"),
        format_func=lambda m: "⚡ Inference trực tiếp" if m == "live" else "📦 Lấy từ kết quả có sẵn",
        selection_mode="single",
        required=True,
        key="main_inference_mode",
    )
    if chosen_mode and chosen_mode != st.session_state.get("inference_mode"):
        st.session_state["inference_mode"] = chosen_mode
        st.session_state["bilstm_card_result"] = None
        st.session_state["phobert_card_result"] = None
        st.session_state["llm_card_result"] = None
        if chosen_mode == "json":
            # Đảm bảo văn bản đang hiển thị khớp 1 câu trong tập test đã lưu sẵn
            gt_cur = st.session_state.get("ground_truth")
            if gt_cur is not None:
                gt_plain = " ".join(gt_cur[0]).replace("_", " ")
                if normalize_lookup_key(user_text) != normalize_lookup_key(gt_plain):
                    st.session_state["input_text"] = gt_plain
            elif test_sentences:
                init_tokens, init_tags = test_sentences[0]
                st.session_state["input_text"] = " ".join(init_tokens).replace("_", " ")
                st.session_state["ground_truth"] = (init_tokens, init_tags)
            st.session_state["has_run_comparison"] = True
        else:
            st.session_state["has_run_comparison"] = False
        st.rerun()

inference_mode = st.session_state.get("inference_mode", "live")

with col_run:
    if inference_mode == "live":
        btn_predict = st.button(
            "🚀 So Sánh 3 Mô Hình (Inference trực tiếp)",
            type="primary",
            use_container_width=True,
        )
    else:
        btn_predict = False
        if st.button(
            "🎲 Random Câu Mới & Hiện Kết Quả Ngay (Từ JSON)",
            type="primary",
            use_container_width=True,
        ):
            _pick_random_sentence(st.session_state.get("random_group", "all"))
if btn_predict:
    st.session_state["has_run_comparison"] = True

should_show_results = (inference_mode == "json") or bool(st.session_state.get("has_run_comparison"))
text_to_eval = user_text.strip()
lookup_key = normalize_lookup_key(text_to_eval) if text_to_eval else ""

# Chọn chế độ xem: Cả 3 mô hình song song hoặc mở rộng riêng 1 mô hình toàn màn hình
if "focused_model" not in st.session_state:
    st.session_state["focused_model"] = "all"

chosen_focus = st.segmented_control(
    "Chế độ hiển thị mô hình",
    label_visibility="collapsed",
    options=["all", "bilstm", "phobert", "llm"],
    default=st.session_state["focused_model"],
    format_func=lambda m: {
        "all": "📊 Cả 3 mô hình",
        "bilstm": "🔍 Mở rộng: 1. BiLSTM-CRF",
        "phobert": "🔍 Mở rộng: 2. PhoBERT-CRF",
        "llm": "🔍 Mở rộng: 3. LLM",
    }[m],
    selection_mode="single",
    required=True,
    key="main_focused_model",
)
if chosen_focus:
    st.session_state["focused_model"] = chosen_focus
focused_model = st.session_state["focused_model"]

if focused_model == "all":
    col1, col2, col3 = st.columns(3)
else:
    col1 = st.container() if focused_model == "bilstm" else None
    col2 = st.container() if focused_model == "phobert" else None
    col3 = st.container() if focused_model == "llm" else None

# ----------------------------------------------------
# CỘT 1: BiLSTM-CRF (From Scratch - TV1)
# ----------------------------------------------------
if col1 is not None:
    with col1:
        card1_placeholder = st.empty()
        if not text_to_eval:
            card1_html = render_model_card(
                title="1. BiLSTM-CRF",
                subtitle="Char-CNN + Word2Vec + CRF (From scratch)",
                title_color="var(--ner-title-bilstm)",
                status_badge="⏸️ Chờ nhập liệu",
                status_message="Vui lòng nhập văn bản hoặc bấm '🎲 Random' để nạp câu kiểm thử.",
            )
        elif not should_show_results:
            card1_html = render_model_card(
                title="1. BiLSTM-CRF",
                subtitle="Char-CNN + Word2Vec + CRF (From scratch)",
                title_color="var(--ner-title-bilstm)",
                status_badge="⏸️ Chờ kích hoạt",
                status_message="Nhấn nút '🚀 So Sánh 3 Mô Hình' ở trên để bắt đầu suy luận.",
            )
        else:
            if btn_predict or st.session_state.get("bilstm_card_result") is None:
                if inference_mode == "json":
                    pre_bilstm = get_precomputed_bilstm_index().get(lookup_key)
                    if pre_bilstm is not None:
                        tokens1, tags1 = pre_bilstm
                        card1_html = render_model_card(
                            title="1. BiLSTM-CRF",
                            subtitle="Char-CNN + Word2Vec + CRF (test_pred.tsv)",
                            title_color="var(--ner-title-bilstm)",
                            custom_badge="📦 Từ file lưu sẵn",
                            tokens=tokens1,
                            tags=tags1,
                        )
                    else:
                        card1_html = render_model_card(
                            title="1. BiLSTM-CRF",
                            subtitle="Char-CNN + Word2Vec + CRF (From scratch)",
                            title_color="var(--ner-title-bilstm)",
                            status_badge="ℹ️ Ngoài tập test",
                            status_message="Câu này không nằm trong 3.000 câu test đã lưu sẵn. Bấm '🎲 Random' hoặc chuyển sang '⚡ Inference trực tiếp' để chạy mô hình thật.",
                        )
                else:
                    if not model_loader.bilstm_done.is_set():
                        card1_placeholder.markdown(
                            render_model_card(
                                title="1. BiLSTM-CRF",
                                subtitle="Char-CNN + Word2Vec + CRF (From scratch)",
                                title_color="var(--ner-title-bilstm)",
                                loading_badge="Đang nạp model",
                                loading_message="Đang hoàn tất nạp checkpoint BiLSTM-CRF...",
                                loading_detail="Mô hình đang được nạp ngầm vào RAM và sẽ suy luận ngay khi sẵn sàng.",
                            ),
                            unsafe_allow_html=True,
                        )
                    bilstm_model, bilstm_status = model_loader.wait_bilstm()
                    if bilstm_model is not None:
                        try:
                            t0 = time.perf_counter()
                            pred_pairs = bilstm_model.predict(text_to_eval)
                            lat1 = (time.perf_counter() - t0) * 1000.0
                            tokens1 = [p[0] for p in pred_pairs]
                            tags1 = [p[1] for p in pred_pairs]
                            card1_html = render_model_card(
                                title="1. BiLSTM-CRF",
                                subtitle="Char-CNN + Word2Vec + CRF (From scratch)",
                                title_color="var(--ner-title-bilstm)",
                                latency_ms=lat1,
                                tokens=tokens1,
                                tags=tags1,
                            )
                        except Exception as e:
                            card1_html = render_model_card(
                                title="1. BiLSTM-CRF",
                                subtitle="Char-CNN + Word2Vec + CRF (From scratch)",
                                title_color="var(--ner-title-bilstm)",
                                error_message=f"Lỗi khi thực thi mô hình BiLSTM-CRF: {e}",
                            )
                    else:
                        card1_html = render_model_card(
                            title="1. BiLSTM-CRF",
                            subtitle="Char-CNN + Word2Vec + CRF (From scratch)",
                            title_color="var(--ner-title-bilstm)",
                            status_message=f"Không thể nạp checkpoint BiLSTM-CRF ({bilstm_status}). Vui lòng kiểm tra file checkpoints/bilstm_crf/best.pt.",
                        )
                st.session_state["bilstm_card_result"] = card1_html
            else:
                card1_html = st.session_state["bilstm_card_result"]

        card1_placeholder.markdown(card1_html, unsafe_allow_html=True)

# ----------------------------------------------------
# CỘT 2: PhoBERT-CRF (Pretrained SOTA - TV2)
# ----------------------------------------------------
if col2 is not None:
    with col2:
        card2_placeholder = st.empty()
        phobert_subtitle = "vinai/phobert-base-v2 + CRF (Pretrained)"
        if model_loader.phobert_model is not None:
            m_cfg = model_loader.phobert_model.cfg.get("model", {})
            head_name = "CRF" if m_cfg.get("use_crf", True) else "Linear"
            phobert_subtitle = f"{m_cfg.get('name', 'vinai/phobert-base-v2')} + {head_name} (Pretrained)"

        if not text_to_eval:
            card2_html = render_model_card(
                title="2. PhoBERT-CRF",
                subtitle=phobert_subtitle,
                title_color="var(--ner-title-phobert)",
                status_badge="⏸️ Chờ nhập liệu",
                status_message="Vui lòng nhập văn bản hoặc bấm '🎲 Random' để nạp câu kiểm thử.",
            )
        elif not should_show_results:
            card2_html = render_model_card(
                title="2. PhoBERT-CRF",
                subtitle=phobert_subtitle,
                title_color="var(--ner-title-phobert)",
                status_badge="⏸️ Chờ kích hoạt",
                status_message="Nhấn nút '🚀 So Sánh 3 Mô Hình' ở trên để bắt đầu suy luận.",
            )
        else:
            if btn_predict or st.session_state.get("phobert_card_result") is None:
                if inference_mode == "json":
                    pre_phobert = get_precomputed_phobert_index().get(lookup_key)
                    if pre_phobert is not None:
                        tokens2, tags2 = pre_phobert
                        card2_html = render_model_card(
                            title="2. PhoBERT-CRF",
                            subtitle="vinai/phobert-base-v2 + CRF (test_pred.tsv)",
                            title_color="var(--ner-title-phobert)",
                            custom_badge="📦 Từ file lưu sẵn",
                            tokens=tokens2,
                            tags=tags2,
                        )
                    else:
                        card2_html = render_model_card(
                            title="2. PhoBERT-CRF",
                            subtitle=phobert_subtitle,
                            title_color="var(--ner-title-phobert)",
                            status_badge="ℹ️ Ngoài tập test",
                            status_message="Câu này không nằm trong 3.000 câu test đã lưu sẵn. Bấm '🎲 Random' hoặc chuyển sang '⚡ Inference trực tiếp' để chạy mô hình thật.",
                        )
                else:
                    if not model_loader.phobert_done.is_set():
                        card2_placeholder.markdown(
                            render_model_card(
                                title="2. PhoBERT-CRF",
                                subtitle=phobert_subtitle,
                                title_color="var(--ner-title-phobert)",
                                loading_badge="Đang nạp model",
                                loading_message="Đang hoàn tất nạp checkpoint PhoBERT-CRF...",
                                loading_detail="Mô hình đang được nạp ngầm vào RAM và sẽ suy luận ngay khi sẵn sàng.",
                            ),
                            unsafe_allow_html=True,
                        )
                    phobert_model, phobert_status = model_loader.wait_phobert()
                    if phobert_model is not None:
                        m_cfg = phobert_model.cfg.get("model", {})
                        head_name = "CRF" if m_cfg.get("use_crf", True) else "Linear"
                        phobert_subtitle = f"{m_cfg.get('name', 'vinai/phobert-base-v2')} + {head_name} (Pretrained)"
                        try:
                            t0 = time.perf_counter()
                            pred_pairs2 = phobert_model.predict(text_to_eval)
                            lat2 = (time.perf_counter() - t0) * 1000.0
                            tokens2 = [p[0] for p in pred_pairs2]
                            tags2 = [p[1] for p in pred_pairs2]
                            card2_html = render_model_card(
                                title="2. PhoBERT-CRF",
                                subtitle=phobert_subtitle,
                                title_color="var(--ner-title-phobert)",
                                latency_ms=lat2,
                                tokens=tokens2,
                                tags=tags2,
                            )
                        except Exception as e:
                            card2_html = render_model_card(
                                title="2. PhoBERT-CRF",
                                subtitle=phobert_subtitle,
                                title_color="var(--ner-title-phobert)",
                                error_message=f"Lỗi khi thực thi mô hình PhoBERT-CRF: {e}",
                            )
                    else:
                        card2_html = render_model_card(
                            title="2. PhoBERT-CRF",
                            subtitle=phobert_subtitle,
                            title_color="var(--ner-title-phobert)",
                            status_message=f"Không thể nạp checkpoint PhoBERT ({phobert_status}). Vui lòng kiểm tra file checkpoints/phobert/best.pt.",
                        )
                st.session_state["phobert_card_result"] = card2_html
            else:
                card2_html = st.session_state["phobert_card_result"]

        card2_placeholder.markdown(card2_html, unsafe_allow_html=True)

# ----------------------------------------------------
# CỘT 3: LLM In-Context Learning (TV3) - CHỈ CHẠY KHI NHẤN NÚT
# ----------------------------------------------------
if col3 is not None:
    with col3:
        llm_strategy_name = "Few-shot" if shot_type == "few_shot" else "Zero-shot"
        llm_title = "3. LLM"
        llm_subtitle = f"{model_name} • {llm_strategy_name}"
        card3_placeholder = st.empty()

        if not text_to_eval:
            card3_html = render_model_card(
                title=llm_title,
                subtitle=llm_subtitle,
                title_color="var(--ner-title-llm)",
                status_badge="⏸️ Chờ nhập liệu",
                status_message="Vui lòng nhập văn bản hoặc bấm '🎲 Random' để nạp câu kiểm thử.",
            )
            card3_placeholder.markdown(card3_html, unsafe_allow_html=True)
        elif not should_show_results:
            card3_html = render_model_card(
                title=llm_title,
                subtitle=llm_subtitle,
                title_color="var(--ner-title-llm)",
                status_badge="⏸️ Chờ kích hoạt",
                status_message="Nhấn nút '🚀 So Sánh 3 Mô Hình' ở trên để gửi prompt tới LLM.",
            )
            card3_placeholder.markdown(card3_html, unsafe_allow_html=True)
        else:
            if btn_predict or st.session_state.get("llm_card_result") is None:
                if inference_mode == "json":
                    pre_llm = get_precomputed_llm_index(shot_type).get(lookup_key)
                    if pre_llm is not None:
                        tokens3, tags3 = pre_llm
                        card3_html = render_model_card(
                            title=llm_title,
                            subtitle=f"gemini-3.5-flash-lite • {llm_strategy_name} (JSON)",
                            title_color="var(--ner-title-llm)",
                            custom_badge="📦 Từ file JSON",
                            tokens=tokens3,
                            tags=tags3,
                        )
                    else:
                        card3_html = render_model_card(
                            title=llm_title,
                            subtitle=f"gemini-3.5-flash-lite • {llm_strategy_name} (JSON)",
                            title_color="var(--ner-title-llm)",
                            status_badge="ℹ️ Ngoài tập test",
                            status_message="Câu này không nằm trong 3.000 câu test đã lưu sẵn trong file JSON. Bấm '🎲 Random' hoặc chuyển sang '⚡ Inference trực tiếp' để gọi API.",
                        )
                elif not api_key:
                    card3_html = render_model_card(
                        title=llm_title,
                        subtitle=llm_subtitle,
                        title_color="var(--ner-title-llm)",
                        status_badge="⚠️ Thiếu API Key",
                        status_message=f"Chưa tìm thấy biến môi trường {api_key_env_var} trong file .env. Vui lòng cấu hình {api_key_env_var}=... trong file .env để gọi mô hình.",
                    )
                else:
                    def _render_llm_loading(
                        badge: str,
                        message: str,
                        detail: str,
                        tone: str = "info",
                    ) -> None:
                        loading_html = render_model_card(
                            title=llm_title,
                            subtitle=llm_subtitle,
                            title_color="var(--ner-title-llm)",
                            loading_badge=badge,
                            loading_message=message,
                            loading_detail=detail,
                            loading_tone=tone,
                        )
                        card3_placeholder.markdown(loading_html, unsafe_allow_html=True)

                    def _on_llm_status(status: Dict[str, Any]) -> None:
                        state = status.get("state")
                        attempt = status.get("attempt", 1)
                        max_retries = status.get("max_retries", 4)
                        if state == "sending":
                            if attempt <= 1:
                                _render_llm_loading(
                                    badge="Đang gửi request",
                                    message=f"Đang gửi request tới {model_name}...",
                                    detail=f"Chiến lược {llm_strategy_name} • Đang chờ phản hồi từ máy chủ API (Lần {attempt}/{max_retries})...",
                                    tone="info",
                                )
                            else:
                                _render_llm_loading(
                                    badge=f"Đang gửi lại ({attempt}/{max_retries})",
                                    message=f"Đang gửi lại request tới {model_name} (Lần {attempt}/{max_retries})...",
                                    detail=f"Chiến lược {llm_strategy_name} • Đang chờ phản hồi từ máy chủ API...",
                                    tone="info",
                                )
                        elif state == "retrying_wait":
                            next_attempt = status.get("next_attempt", attempt + 1)
                            wait_s = status.get("wait_seconds", 2)
                            err_raw = str(status.get("error", "")).strip()
                            err_brief = err_raw.splitlines()[0][:140] if err_raw else "Lỗi kết nối tạm thời"
                            _render_llm_loading(
                                badge=f"Chờ gửi lại ({next_attempt}/{max_retries})",
                                message=f"Đang chờ {wait_s}s trước khi gửi lại request (Lần {next_attempt}/{max_retries})...",
                                detail=f"Lần {attempt} gặp sự cố: {err_brief}",
                                tone="warning",
                            )

                    _render_llm_loading(
                        badge="Đang gửi request",
                        message=f"Đang gửi request tới {model_name}...",
                        detail=f"Chiến lược {llm_strategy_name} • Đang chuẩn bị và chờ phản hồi từ máy chủ API...",
                        tone="info",
                    )

                    try:
                        from src.llm_experiments.run_llm_eval import LLMClient

                        client = LLMClient(provider=provider, model=model_name, api_key=api_key)
                        prompt = build_ner_prompt(text_to_eval, dataset="phoner", shot_type=shot_type)

                        t0 = time.perf_counter()
                        raw_out = client.generate(prompt, on_status=_on_llm_status)
                        lat3 = (time.perf_counter() - t0) * 1000.0

                        raw_tokens = tokenize_for_ner(text_to_eval)
                        tags3, _ = parse_llm_response_to_bio(raw_tokens, raw_out)

                        card3_html = render_model_card(
                            title=llm_title,
                            subtitle=llm_subtitle,
                            title_color="var(--ner-title-llm)",
                            latency_ms=lat3,
                            tokens=raw_tokens,
                            tags=tags3,
                        )
                    except Exception as e:
                        card3_html = render_model_card(
                            title=llm_title,
                            subtitle=llm_subtitle,
                            title_color="var(--ner-title-llm)",
                            error_message=f"Lỗi gọi API ({model_name}): {e}",
                        )
                st.session_state["llm_card_result"] = card3_html
            else:
                card3_html = st.session_state["llm_card_result"]

            card3_placeholder.markdown(card3_html, unsafe_allow_html=True)

# ----------------------------------------------------
# BẢNG CHÚ THÍCH NHÃN THỰC THỂ (ĐẨY XUỐNG DƯỚI PHẦN BODY)
# ----------------------------------------------------
st.markdown("---")
tag_items_html = []
for tag_name, desc in TAG_DESCRIPTIONS.items():
    color = TAG_COLORS[tag_name]
    tag_items_html.append(
        f'<div style="background: var(--ner-surface-subtle); border: 1px solid var(--ner-card-border); border-radius: 8px; padding: 9px 12px; '
        f'display: flex; align-items: center; justify-content: space-between; gap: 10px;">'
        f'<span style="display: inline-block; padding: 3px 8px; font-size: 0.78rem; border-radius: 4px; '
        f'background: {color["bg"]}; border: 1px solid {color["border"]}; color: var(--ner-entity-text); font-weight: 700; white-space: nowrap;">'
        f'{tag_name}</span>'
        f'<span style="font-size: 0.8rem; color: var(--ner-text-secondary); text-align: right;">{desc}</span>'
        f'</div>'
    )

legend_box_html = f"""
<div class="tag-legend-card">
    <div style="font-size: 1.15rem; font-weight: 700; color: var(--ner-text-primary); margin-bottom: 4px; display: flex; align-items: center; gap: 8px;">
        <span>🎨 BẢNG CHÚ THÍCH NHÃN THỰC THỂ</span>
    </div>
    <p style="font-size: 0.86rem; color: var(--ner-text-secondary); margin-bottom: 16px;">
        Quy chuẩn mã màu cho 10 loại thực thể được nhận dạng trong văn bản (tập PhoNER-COVID19):
    </p>
    <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 10px;">
        {''.join(tag_items_html)}
    </div>
</div>
"""
st.markdown(strip_indent(legend_box_html), unsafe_allow_html=True)

