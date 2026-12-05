from __future__ import annotations

import html
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from dotenv import load_dotenv

# Đảm bảo đường dẫn import tới thư mục gốc của project
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import importlib
import app.utils
import src.llm_experiments.parser
import src.llm_experiments.run_llm_eval
importlib.reload(app.utils)
importlib.reload(src.llm_experiments.parser)
importlib.reload(src.llm_experiments.run_llm_eval)

from app.utils import (
    TAG_COLORS,
    get_card_badge_and_body,
    render_model_card,
    render_tokens_html_content,
    strip_indent,
)
from src.data_loader.conll_dataset import read_conll
from src.llm_experiments.parser import parse_llm_response_to_bio, tokenize_for_ner
from src.llm_experiments.prompts import build_ner_prompt
from src.llm_experiments.run_llm_eval import AVAILABLE_MODELS, DEFAULT_MODEL_ID

load_dotenv()

# Mô tả nhãn thực thể tiếng Việt trực quan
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
    "PER": "Thực thể Người (Chuẩn VLSP NER)",
    "LOC": "Địa danh, địa điểm (Chuẩn VLSP NER)",
    "ORG": "Tổ chức, đoàn thể (Chuẩn VLSP NER)",
    "MISC": "Thực thể hỗn hợp / khác (Chuẩn VLSP NER)",
}

# Cấu hình giao diện Streamlit: Bỏ sidebar, hiển thị full-width
st.set_page_config(
    page_title="Vietnamese NER | 3 Trường Phái Học Sâu",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS giao diện hiện đại & ẩn triệt để sidebar panel
st.markdown(
    """
    <style>
        /* Ẩn hoàn toàn sidebar và nút điều khiển mở sidebar */
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        section[data-testid="stSidebar"] {
            display: none !important;
        }

        .main-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid #334155;
            padding: 24px;
            border-radius: 14px;
            margin-bottom: 20px;
            box-shadow: 0 8px 20px -4px rgba(0, 0, 0, 0.4);
        }
        .header-title {
            font-size: 2.1rem;
            font-weight: 800;
            background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }
        .header-subtitle {
            color: #94a3b8;
            font-size: 1.0rem;
            margin: 0;
        }
        .badge-tag {
            display: inline-block;
            padding: 3px 10px;
            font-size: 0.78rem;
            font-weight: 600;
            border-radius: 9999px;
            margin-right: 6px;
        }
        .badge-uet {
            background: rgba(56, 189, 248, 0.15);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.3);
        }
        .badge-dl {
            background: rgba(168, 85, 247, 0.15);
            color: #c084fc;
            border: 1px solid rgba(168, 85, 247, 0.3);
        }
        .tag-legend-card {
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 20px 24px;
            margin-top: 24px;
            margin-bottom: 24px;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
        }
        @keyframes ner-spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        /* Không làm mờ các phần tử tĩnh bên dưới (bảng chú thích, bảng so sánh) trong lúc chờ LLM phản hồi */
        [data-stale="true"] {
            opacity: 1 !important;
            transition: none !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang nạp mô hình BiLSTM-CRF từ checkpoint...")
def get_bilstm_predictor():
    """Nạp predictor BiLSTM-CRF trực tiếp từ checkpoint đã huấn luyện."""
    search_paths = [
        ROOT_DIR / "checkpoints" / "bilstm_crf" / "best.pt",
        ROOT_DIR / "checkpoints" / "bilstm_crf" / "best_model.pt",
        ROOT_DIR / "checkpoints" / "test_run" / "best.pt",
    ]
    ckpt_path = None
    for p in search_paths:
        if p.exists():
            ckpt_path = p
            break

    if ckpt_path is None:
        for pattern in ("bilstm*/**/*.pt", "test_run/**/*.pt"):
            candidates = sorted((ROOT_DIR / "checkpoints").glob(pattern))
            if candidates:
                ckpt_path = candidates[0]
                break

    if ckpt_path is None:
        return None, "Chưa tìm thấy file weights (.pt)"

    try:
        from src.models.bilstm_crf.inference import BiLSTMCRFPredictor
        predictor = BiLSTMCRFPredictor(checkpoint_path=ckpt_path)
        return predictor, str(ckpt_path.relative_to(ROOT_DIR))
    except Exception as e:
        return None, f"Lỗi khi nạp checkpoint: {e}"


@st.cache_resource(show_spinner="Đang nạp mô hình PhoBERT-CRF từ checkpoint...")
def get_phobert_predictor():
    """Nạp predictor PhoBERT-CRF trực tiếp từ checkpoint đã huấn luyện."""
    search_paths = [
        ROOT_DIR / "checkpoints" / "phobert" / "best.pt",
        ROOT_DIR / "checkpoints" / "phobert" / "best_model.pt",
    ]
    ckpt_path = None
    for p in search_paths:
        if p.exists():
            ckpt_path = p
            break

    if ckpt_path is None:
        for pattern in ("phobert/*.pt", "phobert*/**/*.pt"):
            candidates = sorted((ROOT_DIR / "checkpoints").glob(pattern))
            if candidates:
                ckpt_path = candidates[0]
                break

    if ckpt_path is None:
        return None, "Chưa tìm thấy file weights (.pt) trong checkpoints/phobert/"

    try:
        from src.models.pretrained.transformer_ner import TransformerNERPredictor
        predictor = TransformerNERPredictor(checkpoint_path=ckpt_path)
        return predictor, str(ckpt_path.relative_to(ROOT_DIR))
    except Exception as e:
        return None, f"Lỗi khi nạp checkpoint: {e}"


@st.cache_data
def load_test_sentences() -> List[Tuple[List[str], List[str]]]:
    """Tải và lọc các câu có chứa thực thể trong tập test.conll."""
    test_path = ROOT_DIR / "data" / "processed" / "word" / "test.conll"
    if not test_path.exists():
        test_path = ROOT_DIR / "data" / "processed" / "syllable" / "test.conll"
    if not test_path.exists():
        return []
    sents = read_conll(test_path)
    with_entities = [s for s in sents if any(t != "O" for t in s[1])]
    return with_entities if with_entities else sents


# Khởi tạo state mặc định cho cấu hình mô hình LLM và chiến lược prompting
if "selected_model_id" not in st.session_state:
    st.session_state["selected_model_id"] = DEFAULT_MODEL_ID

if "shot_type" not in st.session_state:
    st.session_state["shot_type"] = "few_shot"

bilstm_model, bilstm_status = get_bilstm_predictor()
phobert_model, phobert_status = get_phobert_predictor()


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
            <span class="badge-tag" style="background: rgba(34, 197, 94, 0.15); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.3);">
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

# Thanh điều khiển: Tiêu đề + Nút Random + Nút Cài Đặt (Popover) co gọn tự nhiên
col_label, col_random, col_settings = st.columns([7.0, 1.2, 1.2], gap="small", vertical_alignment="bottom")
with col_label:
    st.markdown("##### 📝 Nhập câu văn bản tiếng Việt cần nhận dạng thực thể:")
with col_random:
    if st.button("🎲 Random", use_container_width=True, help="Lấy ngẫu nhiên 1 câu thực tế từ file test.conll"):
        if test_sentences:
            rand_sent = random.choice(test_sentences)
            tokens, tags = rand_sent
            raw_sentence_text = " ".join(tokens).replace("_", " ")
            st.session_state["input_text"] = raw_sentence_text
            st.session_state["ground_truth"] = (tokens, tags)
            # Tuyệt đối không gọi mô hình hay thuật toán khi bấm Random
            st.session_state["has_run_comparison"] = False
            st.session_state["bilstm_card_result"] = None
            st.session_state["phobert_card_result"] = None
            st.session_state["llm_card_result"] = None
            st.rerun()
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

        st.markdown("---")
        st.markdown("##### 📦 Trạng Thái Các Mô Hình Local:")
        if bilstm_model is not None:
            st.success(f"🟢 **BiLSTM-CRF:** Đã kết nối (`{bilstm_status}`)")
        else:
            st.warning(f"🟡 **BiLSTM-CRF:** {bilstm_status}")
        if phobert_model is not None:
            st.success(f"🟢 **PhoBERT-CRF:** Đã kết nối (`{phobert_status}`)")
        else:
            st.warning(f"🟡 **PhoBERT-CRF:** {phobert_status}")

        # Cập nhật reactive khi thay đổi trong popover
        if chosen_model != st.session_state.get("selected_model_id"):
            st.session_state["selected_model_id"] = chosen_model
            st.session_state["llm_card_result"] = None
            st.rerun()

        if chosen_shot and chosen_shot != st.session_state.get("shot_type"):
            st.session_state["shot_type"] = chosen_shot
            st.session_state["llm_card_result"] = None
            st.rerun()

# Ô nhập văn bản người dùng
user_text = st.text_area(
    label="Văn bản đầu vào",
    label_visibility="collapsed",
    value=st.session_state["input_text"],
    height=85,
)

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
            f'background: rgba(30, 41, 59, 0.7); border: 1px dashed #475569; border-radius: 8px; line-height: 2.0;">'
            f'<span style="font-weight: 700; color: #38bdf8; font-size: 0.82rem; margin-right: 8px; text-transform: uppercase;">'
            f'🎯 Nhãn chuẩn (Ground-Truth):</span>{gt_html}</div>'
        )
        st.markdown(strip_indent(gt_box), unsafe_allow_html=True)

# Nút kích hoạt so sánh
btn_predict = st.button("🚀 So Sánh 3 Mô Hình", type="primary", use_container_width=True)
if btn_predict:
    st.session_state["has_run_comparison"] = True

text_to_eval = user_text.strip()

# Chia 3 cột so sánh trực tiếp
col1, col2, col3 = st.columns(3)

# ----------------------------------------------------
# CỘT 1: BiLSTM-CRF (From Scratch - TV1)
# ----------------------------------------------------
with col1:
    if not text_to_eval:
        card1_html = render_model_card(
            title="1. BiLSTM-CRF",
            subtitle="Char-CNN + Word2Vec + CRF (From scratch)",
            title_color="#38bdf8",
            status_badge="⏸️ Chờ nhập liệu",
            status_message="Vui lòng nhập văn bản hoặc bấm '🎲 Random' để nạp câu kiểm thử.",
        )
    elif not st.session_state.get("has_run_comparison"):
        card1_html = render_model_card(
            title="1. BiLSTM-CRF",
            subtitle="Char-CNN + Word2Vec + CRF (From scratch)",
            title_color="#38bdf8",
            status_badge="⏸️ Chờ kích hoạt",
            status_message="Nhấn nút '🚀 So Sánh 3 Mô Hình' ở trên để bắt đầu suy luận.",
        )
    else:
        if btn_predict or st.session_state.get("bilstm_card_result") is None:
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
                        title_color="#38bdf8",
                        latency_ms=lat1,
                        tokens=tokens1,
                        tags=tags1,
                    )
                except Exception as e:
                    card1_html = render_model_card(
                        title="1. BiLSTM-CRF",
                        subtitle="Char-CNN + Word2Vec + CRF (From scratch)",
                        title_color="#38bdf8",
                        error_message=f"Lỗi khi thực thi mô hình BiLSTM-CRF: {e}",
                    )
            else:
                card1_html = render_model_card(
                    title="1. BiLSTM-CRF",
                    subtitle="Char-CNN + Word2Vec + CRF (From scratch)",
                    title_color="#38bdf8",
                    status_message="Chưa tìm thấy checkpoint (.pt) trong checkpoints/bilstm_crf/. Vui lòng huấn luyện mô hình để đo đạc thực tế.",
                )
            st.session_state["bilstm_card_result"] = card1_html
        else:
            card1_html = st.session_state["bilstm_card_result"]

    st.markdown(card1_html, unsafe_allow_html=True)

# ----------------------------------------------------
# CỘT 2: PhoBERT-CRF (Pretrained SOTA - TV2)
# ----------------------------------------------------
with col2:
    phobert_subtitle = "vinai/phobert-base-v2 + CRF (Pretrained)"
    if phobert_model is not None:
        m_cfg = phobert_model.cfg.get("model", {})
        head_name = "CRF" if m_cfg.get("use_crf", True) else "Linear"
        phobert_subtitle = f"{m_cfg.get('name', 'vinai/phobert-base-v2')} + {head_name} (Pretrained)"

    if not text_to_eval:
        card2_html = render_model_card(
            title="2. PhoBERT-CRF",
            subtitle=phobert_subtitle,
            title_color="#818cf8",
            status_badge="⏸️ Chờ nhập liệu",
            status_message="Vui lòng nhập văn bản hoặc bấm '🎲 Random' để nạp câu kiểm thử.",
        )
    elif not st.session_state.get("has_run_comparison"):
        card2_html = render_model_card(
            title="2. PhoBERT-CRF",
            subtitle=phobert_subtitle,
            title_color="#818cf8",
            status_badge="⏸️ Chờ kích hoạt",
            status_message="Nhấn nút '🚀 So Sánh 3 Mô Hình' ở trên để bắt đầu suy luận.",
        )
    else:
        if btn_predict or st.session_state.get("phobert_card_result") is None:
            if phobert_model is not None:
                try:
                    t0 = time.perf_counter()
                    pred_pairs2 = phobert_model.predict(text_to_eval)
                    lat2 = (time.perf_counter() - t0) * 1000.0
                    tokens2 = [p[0] for p in pred_pairs2]
                    tags2 = [p[1] for p in pred_pairs2]
                    card2_html = render_model_card(
                        title="2. PhoBERT-CRF",
                        subtitle=phobert_subtitle,
                        title_color="#818cf8",
                        latency_ms=lat2,
                        tokens=tokens2,
                        tags=tags2,
                    )
                except Exception as e:
                    card2_html = render_model_card(
                        title="2. PhoBERT-CRF",
                        subtitle=phobert_subtitle,
                        title_color="#818cf8",
                        error_message=f"Lỗi khi thực thi mô hình PhoBERT-CRF: {e}",
                    )
            else:
                card2_html = render_model_card(
                    title="2. PhoBERT-CRF",
                    subtitle=phobert_subtitle,
                    title_color="#818cf8",
                    status_message=f"Không thể nạp checkpoint PhoBERT ({phobert_status}). Vui lòng kiểm tra file checkpoints/phobert/best.pt.",
                )
            st.session_state["phobert_card_result"] = card2_html
        else:
            card2_html = st.session_state["phobert_card_result"]

    st.markdown(card2_html, unsafe_allow_html=True)

# ----------------------------------------------------
# CỘT 3: LLM In-Context Learning (TV3) - CHỈ CHẠY KHI NHẤN NÚT
# ----------------------------------------------------
with col3:
    llm_strategy_name = "Few-shot" if shot_type == "few_shot" else "Zero-shot"
    llm_title = "3. LLM"
    llm_subtitle = f"{model_name} • {llm_strategy_name}"
    card3_placeholder = st.empty()

    if not text_to_eval:
        card3_html = render_model_card(
            title=llm_title,
            subtitle=llm_subtitle,
            title_color="#c084fc",
            status_badge="⏸️ Chờ nhập liệu",
            status_message="Vui lòng nhập văn bản hoặc bấm '🎲 Random' để nạp câu kiểm thử.",
        )
        card3_placeholder.markdown(card3_html, unsafe_allow_html=True)
    elif not st.session_state.get("has_run_comparison"):
        card3_html = render_model_card(
            title=llm_title,
            subtitle=llm_subtitle,
            title_color="#c084fc",
            status_badge="⏸️ Chờ kích hoạt",
            status_message="Nhấn nút '🚀 So Sánh 3 Mô Hình' ở trên để gửi prompt tới LLM.",
        )
        card3_placeholder.markdown(card3_html, unsafe_allow_html=True)
    else:
        if btn_predict or st.session_state.get("llm_card_result") is None:
            if not api_key:
                card3_html = render_model_card(
                    title=llm_title,
                    subtitle=llm_subtitle,
                    title_color="#c084fc",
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
                        title_color="#c084fc",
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
                        title_color="#c084fc",
                        latency_ms=lat3,
                        tokens=raw_tokens,
                        tags=tags3,
                    )
                except Exception as e:
                    card3_html = render_model_card(
                        title=llm_title,
                        subtitle=llm_subtitle,
                        title_color="#c084fc",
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
for tag_name, color in TAG_COLORS.items():
    desc = TAG_DESCRIPTIONS.get(tag_name, "Nhãn thực thể")
    tag_items_html.append(
        f'<div style="background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 9px 12px; '
        f'display: flex; align-items: center; justify-content: space-between; gap: 10px;">'
        f'<span style="display: inline-block; padding: 3px 8px; font-size: 0.78rem; border-radius: 4px; '
        f'background: {color["bg"]}; border: 1px solid {color["border"]}; color: #ffffff; font-weight: 700; white-space: nowrap;">'
        f'{tag_name}</span>'
        f'<span style="font-size: 0.8rem; color: #94a3b8; text-align: right;">{desc}</span>'
        f'</div>'
    )

legend_box_html = f"""
<div class="tag-legend-card">
    <div style="font-size: 1.15rem; font-weight: 700; color: #f8fafc; margin-bottom: 4px; display: flex; align-items: center; gap: 8px;">
        <span>🎨 BẢNG CHÚ THÍCH NHÃN THỰC THỂ (NER TAGS)</span>
    </div>
    <p style="font-size: 0.86rem; color: #94a3b8; margin-bottom: 16px;">
        Quy chuẩn mã màu cho từng loại thực thể được nhận dạng trong văn bản (áp dụng cho tập PhoNER-COVID19 và VLSP NER):
    </p>
    <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 10px;">
        {''.join(tag_items_html)}
    </div>
</div>
"""
st.markdown(strip_indent(legend_box_html), unsafe_allow_html=True)

# ----------------------------------------------------
# BẢNG TỔNG HỢP SO SÁNH 3 TRƯỜNG PHÁI
# ----------------------------------------------------
st.markdown("---")
st.subheader("📊 Bảng Đối So Sánh 3 Trường Phái Kỹ Thuật")

comp_table = """
| Tiêu Chí So Sánh | 1. BiLSTM-CRF (From Scratch) | 2. PhoBERT-CRF (Pretrained) | 3. LLM (In-Context Learning) |
| :--- | :--- | :--- | :--- |
| **Cách tiếp cận** | Huấn luyện từ đầu (Word + Char-CNN + CRF) | Tinh chỉnh `vinai/phobert-base-v2` + CRF (mức từ) | Prompting Few-shot (`gemini-3.5-flash-lite`) |
| **Độ trễ suy luận** | **Siêu nhanh (~3.11 ms/câu)** | Nhanh (~8.20 ms/câu trên GPU) | Chậm (~415.65 ms/câu qua API) |
| **Tài nguyên yêu cầu** | Rất nhẹ (~4.24M tham số, chạy tốt trên CPU) | Trung bình (~134.42M tham số, tối ưu với GPU) | Cần API Cloud hoặc GPU lớn |
| **Span F1 (Thực tế)** | **92.63%** *(P: 93.05% / R: 92.20%, 3.000 câu)* | **95.93%** *(P: 95.87% / R: 95.99%, 3.000 câu)* | **89.55%** *(P: 89.04% / R: 90.07%, 3.000 câu)* |
| **Xử lý OOV (Từ mới)** | Khá (**80.83% F1** vs In-Vocab 94.13%) | **Tốt nhất (92.54% F1** vs In-Vocab 96.39%) | Tốt (**87.56% F1** vs In-Vocab 89.81%) |
| **Rủi ro chính** | Giảm Recall trên từ OOV (76.82% R) & bỏ sót (436 FN) | Lệch biên (192 lỗi) & phụ thuộc tách từ đầu vào | Đoán thừa / Hallucination (686 FP) & lệch biên (423 lỗi) |
"""
st.markdown(comp_table)
