from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import requests
from dotenv import load_dotenv
from tqdm import tqdm

# Đảm bảo import được module từ thư mục gốc
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.llm_experiments.parser import (
    parse_batch_llm_response_to_bio,
    parse_llm_response_to_bio,
)
from src.llm_experiments.prompts import (
    build_batch_ner_prompt,
    build_ner_prompt,
    get_ner_response_schema,
    get_system_instruction,
)
from src.llm_experiments.retriever import (
    BM25ExampleRetriever,
    cluster_sentence_indices,
    tokens_to_natural_text,
)

load_dotenv()

DEFAULT_MODEL_ID = "gemini-3.5-flash-lite"
DEFAULT_PROVIDER = "gemini"

# Danh sách mô hình đồng bộ giữa CLI đánh giá và trang Streamlit Demo
AVAILABLE_MODELS: Dict[str, Dict[str, str]] = {
    "gemini-3.5-flash-lite": {
        "label": "gemini-3.5-flash-lite (Google AI Studio - Ưu tiên mặc định, Nhanh & Ổn định)",
        "provider": "gemini",
        "api_key_env": "GEMINI_API_KEY",
    },
    "gemma-4-31b-it": {
        "label": "gemma-4-31b-it (Google AI Studio)",
        "provider": "gemini",
        "api_key_env": "GEMINI_API_KEY",
    },
    "gemini-4-hydrogen": {
        "label": "gemini-4-hydrogen (Google AI Studio - Mới nhất)",
        "provider": "gemini",
        "api_key_env": "GEMINI_API_KEY",
    },
    "gemini-3.8-flash": {
        "label": "gemini-3.8-flash (Google AI Studio)",
        "provider": "gemini",
        "api_key_env": "GEMINI_API_KEY",
    },
    "gemini-3.5-flash": {
        "label": "gemini-3.5-flash (Google AI Studio)",
        "provider": "gemini",
        "api_key_env": "GEMINI_API_KEY",
    },
    "gemini-3-flash-preview": {
        "label": "gemini-3-flash-preview (Google AI Studio - Dự phòng ổn định)",
        "provider": "gemini",
        "api_key_env": "GEMINI_API_KEY",
    },
    "nvidia/nemotron-3.5-lightning-30b-a3b": {
        "label": "nvidia/nemotron-3.5-lightning-30b-a3b (NVIDIA NIM)",
        "provider": "nvidia",
        "api_key_env": "NVIDIA_API_KEY",
    },
    "mistralai/mistral-large-4-1t-a52b": {
        "label": "mistralai/mistral-large-4-1t-a52b (NVIDIA NIM)",
        "provider": "nvidia",
        "api_key_env": "NVIDIA_API_KEY",
    },
}


class LLMClient:
    """Client thống nhất để gọi các nhà cung cấp LLM khác nhau (Gemini/AI Studio, NVIDIA, Groq, OpenAI, Mock)."""

    def __init__(
        self,
        provider: str = DEFAULT_PROVIDER,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 45,
        max_retries: int = 4,
        thinking_level: Optional[str] = None,
    ):
        self.provider = provider.lower()
        self.timeout = timeout
        self.max_retries = max_retries
        self.thinking_level = (
            thinking_level.strip().upper()
            if thinking_level and thinking_level.strip().lower() != "none"
            else None
        )

        # Thiết lập model và endpoint mặc định theo provider
        if self.provider == "gemini":
            self.model = model or DEFAULT_MODEL_ID
            self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        elif self.provider == "nvidia":
            self.model = model or "nvidia/nemotron-3.5-lightning-30b-a3b"
            self.api_key = api_key or os.getenv("NVIDIA_API_KEY")
            self.base_url = base_url or "https://integrate.api.nvidia.com/v1"
        elif self.provider == "groq":
            self.model = model or "llama-3.3-70b-versatile"
            self.api_key = api_key or os.getenv("GROQ_API_KEY")
            self.base_url = base_url or "https://api.groq.com/openai/v1"
        elif self.provider == "openai":
            self.model = model or "gpt-4o-mini"
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
            self.base_url = base_url or "https://api.openai.com/v1"
        elif self.provider == "mock":
            self.model = "mock"
            self.api_key = "mock"
        else:
            raise ValueError(f"Provider không hỗ trợ: {provider}")

        if self.provider != "mock" and not self.api_key:
            raise ValueError(
                f"Chưa cung cấp API Key cho '{self.provider}'. "
                f"Vui lòng thiết lập biến môi trường {self.provider.upper()}_API_KEY hoặc truyền qua --api_key."
            )

    def generate(
        self,
        prompt: str,
        on_status: Optional[Callable[[Dict[str, Any]], None]] = None,
        system_instruction: Optional[str] = None,
        response_schema: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Gửi prompt tới LLM kèm cơ chế tự động thử lại (Retry with exponential backoff)."""
        if self.provider == "mock":
            return "[]"

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            if on_status is not None:
                on_status(
                    {
                        "state": "sending",
                        "attempt": attempt,
                        "max_retries": self.max_retries,
                    }
                )
            try:
                if self.provider == "gemini":
                    return self._call_gemini(
                        prompt,
                        system_instruction=system_instruction,
                        response_schema=response_schema,
                    )
                elif self.provider in ("nvidia", "openai", "groq"):
                    return self._call_openai_compatible(prompt)
            except Exception as e:
                last_error = e
                err_str = str(e).lower()
                # Không thử lại lặp lại nếu lỗi là cạn token hoặc lỗi mã xác thực/bị từ chối
                if any(k in err_str for k in ("finish_reason: length", "http 401", "http 403", "http 404")):
                    raise e
                if attempt == self.max_retries:
                    raise e
                is_rate_limit = "429" in err_str or "quota" in err_str or "rate limit" in err_str
                is_server_busy = "503" in err_str or "unavailable" in err_str or "high demand" in err_str
                sleep_time = max(15, 2 ** (attempt + 1)) if (is_rate_limit or is_server_busy) else 2
                if on_status is not None:
                    for remaining in range(int(sleep_time), 0, -1):
                        on_status(
                            {
                                "state": "retrying_wait",
                                "attempt": attempt,
                                "next_attempt": attempt + 1,
                                "max_retries": self.max_retries,
                                "wait_seconds": remaining,
                                "error": str(e),
                            }
                        )
                        time.sleep(1)
                else:
                    time.sleep(sleep_time)

        raise RuntimeError(f"Gọi {self.provider} ({self.model}) thất bại: {last_error}")

    def _call_gemini(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        response_schema: Optional[Dict[str, Any]] = None,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            f"?key={self.api_key}"
        )
        generation_config: Dict[str, Any] = {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        }
        if response_schema is not None:
            generation_config["responseSchema"] = response_schema
        if self.thinking_level:
            generation_config["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        payload: Dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": generation_config,
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
        except requests.exceptions.Timeout:
            raise RuntimeError(f"Timeout: Google Gemini không phản hồi trong {self.timeout} giây.")

        if resp.status_code != 200:
            err_detail = ""
            try:
                err_detail = resp.json().get("error", {}).get("message") or resp.text[:200]
            except Exception:
                err_detail = resp.text[:200]
            raise RuntimeError(f"HTTP {resp.status_code}: {err_detail}")

        res_json = resp.json()
        candidates = res_json.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            if parts:
                # Bỏ qua các part suy nghĩ nội bộ (thought=True) để lấy đúng phần JSON trả lời
                answer_texts = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
                if answer_texts:
                    return "\n".join(answer_texts)
                return parts[0].get("text", "[]")
        return "[]"

    def _call_openai_compatible(self, prompt: str) -> str:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        max_tok = 16384
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": max_tok,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        except requests.exceptions.Timeout:
            raise RuntimeError(f"Timeout: Máy chủ {self.provider} không phản hồi trong {self.timeout} giây.")
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(f"ConnectionError: Không thể kết nối tới {url} ({e})")

        if resp.status_code != 200:
            err_msg = ""
            try:
                err_json = resp.json()
                err_msg = err_json.get("detail") or err_json.get("message") or resp.text[:200]
            except Exception:
                err_msg = resp.text[:200]
            raise RuntimeError(f"HTTP {resp.status_code}: {err_msg}")

        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("HTTP 200: Máy chủ trả về phản hồi rỗng (không có choices).")

        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        msg = choice.get("message", {})
        content = msg.get("content")
        rc = msg.get("reasoning_content") or ""

        # Nếu mô hình reasoning cạn token trước khi xuất JSON
        if finish_reason == "length" and not content:
            raise RuntimeError(
                f"finish_reason: length (Mô hình reasoning đã tiêu tốn toàn bộ {max_tok} token "
                f"cho suy nghĩ nhưng chưa xuất JSON kết quả)."
            )

        if not content and rc:
            content = rc
        elif content and rc and "[" not in content:
            content = f"{content}\n{rc}"

        if not content or not content.strip():
            raise RuntimeError("HTTP 200: Nội dung phản hồi từ mô hình hoàn toàn rỗng.")

        return content


def run_evaluation(
    input_file: str | Path,
    output_file: str | Path,
    dataset: str = "phoner",
    shot_type: str = "few_shot",
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    max_samples: Optional[int] = None,
    delay: float = 0.5,
    batch_size: int = 1,
    train_conll: Optional[str | Path] = None,
    use_wandb: bool = False,
    wandb_project: str = "vietnamese-ner",
    wandb_entity: Optional[str] = None,
    wandb_run_name: Optional[str] = None,
    wandb_group: Optional[str] = None,
    resume: bool = False,
    thinking_level: Optional[str] = None,
    timeout: Optional[int] = None,
    dynamic_few_shot: bool = False,
    cluster_batches: bool = False,
    num_examples: int = 8,
    use_schema: bool = False,
    strip_underscores: bool = True,
) -> Dict[str, Any]:
    """
    Chạy thực nghiệm đánh giá LLM trên tập CoNLL và lưu kết quả theo chuẩn nhóm.
    """
    if provider is None:
        if model and model in AVAILABLE_MODELS:
            provider = AVAILABLE_MODELS[model]["provider"]
        else:
            provider = DEFAULT_PROVIDER
            if model is None:
                model = DEFAULT_MODEL_ID

    batch_size = max(1, int(batch_size))
    input_path = Path(input_file)
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Khởi tạo client sớm để lấy tên model thực tế nếu model=None
    client_kwargs: Dict[str, Any] = {
        "provider": provider,
        "model": model,
        "api_key": api_key,
        "thinking_level": thinking_level,
    }
    if timeout is not None:
        client_kwargs["timeout"] = timeout
    client = LLMClient(**client_kwargs)

    print(f"\n{'='*60}")
    print(f"BẮT ĐẦU THỰC NGHIỆM LLM NER:")
    print(f"  • File input : {input_path}")
    print(f"  • File output: {output_path}")
    print(f"  • Bộ dữ liệu : {dataset}")
    print(f"  • Chiến lược : {shot_type}")
    print(f"  • Provider   : {provider} (model: {client.model})")
    print(f"  • Batch size : {batch_size}")
    print(f"  • Giới hạn   : {max_samples if max_samples else 'Toàn bộ tập test'}")
    print(f"{'='*60}\n")

    # Lazy-import các module kéo theo PyTorch/W&B/seqeval chỉ khi chạy đánh giá CLI
    from scripts.analyze_oov import compute_oov_metrics, parse_prediction_file
    from src.data_loader.conll_dataset import read_conll
    from src.evaluation.metrics import compute_span_metrics
    from src.evaluation.wandb_logger import (
        build_run_metadata,
        infer_data_level,
        init_wandb_run,
        log_final_evaluation,
    )
    from src.llm_experiments.error_analysis import (
        analyze_span_errors,
        build_sentence_error_records,
        compute_token_confusion_matrix,
    )

    # Đọc dữ liệu CoNLL
    sentences: List[Tuple[List[str], List[str]]] = read_conll(input_path)
    if max_samples and max_samples > 0:
        sentences = sentences[:max_samples]

    total_sentences = len(sentences)
    print(f"-> Đã nạp thành công {total_sentences} câu từ dataset.")

    train_path = Path(train_conll) if train_conll else (input_path.parent / "train.conll")
    train_sents: Optional[List[Tuple[List[str], List[str]]]] = None
    retriever: Optional[BM25ExampleRetriever] = None
    if train_path.exists():
        train_sents = read_conll(train_path)
        if dynamic_few_shot and shot_type == "few_shot":
            retriever = BM25ExampleRetriever(train_sents)
            print(f"-> [BM25] Đã lập chỉ mục {len(train_sents)} câu train cho Dynamic Few-Shot (k={num_examples}).")
    elif dynamic_few_shot and shot_type == "few_shot":
        print(f"-> [CẢNH BÁO] Không tìm thấy '{train_path}', dùng ví dụ tĩnh mặc định.")

    sys_inst: Optional[str] = None
    include_sys = True
    single_schema: Optional[Dict[str, Any]] = None
    batch_schema: Optional[Dict[str, Any]] = None
    if use_schema and client.provider == "gemini":
        sys_inst = get_system_instruction(dataset=dataset, shot_type=shot_type)
        include_sys = False
        single_schema = get_ner_response_schema(dataset=dataset, is_batch=False)
        batch_schema = get_ner_response_schema(dataset=dataset, is_batch=True)

    def _to_prompt_text(toks: List[str]) -> str:
        return tokens_to_natural_text(toks) if strip_underscores else " ".join(toks)

    def _run_chunk(chunk_items: List[Tuple[List[str], List[str]]]) -> Dict[int, Tuple[List[str], float]]:
        batch_tokens = [toks for toks, _ in chunk_items]
        batch_texts = [_to_prompt_text(toks) for toks in batch_tokens]

        if len(chunk_items) == 1:
            custom_ex = (
                retriever.retrieve(batch_tokens[0], top_k=num_examples)
                if retriever is not None
                else None
            )
            prompt = build_ner_prompt(
                batch_texts[0],
                dataset=dataset,
                shot_type=shot_type,
                custom_examples=custom_ex,
                include_system_instruction=include_sys,
            )
            start_t = time.perf_counter()
            raw_response = client.generate(
                prompt,
                system_instruction=sys_inst,
                response_schema=single_schema,
            )
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            pred_tags, _ = parse_llm_response_to_bio(batch_tokens[0], raw_response)
            return {0: (pred_tags, elapsed_ms)}

        custom_ex = (
            retriever.retrieve_for_batch(batch_tokens, top_k=num_examples)
            if retriever is not None
            else None
        )
        batch_prompt = build_batch_ner_prompt(
            batch_texts,
            dataset=dataset,
            shot_type=shot_type,
            custom_examples=custom_ex,
            include_system_instruction=include_sys,
        )
        start_t = time.perf_counter()
        raw_batch_resp = client.generate(
            batch_prompt,
            system_instruction=sys_inst,
            response_schema=batch_schema,
        )
        batch_elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        parsed_map = parse_batch_llm_response_to_bio(batch_tokens, raw_batch_resp)
        per_item_ms = batch_elapsed_ms / len(chunk_items)

        results: Dict[int, Tuple[List[str], float]] = {}
        for j, toks in enumerate(batch_tokens):
            if j in parsed_map:
                results[j] = (parsed_map[j][0], per_item_ms)
            else:
                if delay > 0:
                    time.sleep(delay)
                fb_ex = (
                    retriever.retrieve(toks, top_k=num_examples)
                    if retriever is not None
                    else None
                )
                fb_prompt = build_ner_prompt(
                    batch_texts[j],
                    dataset=dataset,
                    shot_type=shot_type,
                    custom_examples=fb_ex,
                    include_system_instruction=include_sys,
                )
                fb_start = time.perf_counter()
                fb_resp = client.generate(
                    fb_prompt,
                    system_instruction=sys_inst,
                    response_schema=single_schema,
                )
                fb_ms = (time.perf_counter() - fb_start) * 1000.0
                fb_tags, _ = parse_llm_response_to_bio(toks, fb_resp)
                results[j] = (fb_tags, per_item_ms + fb_ms)
        return results

    all_tokens: List[List[str]] = []
    all_true_tags: List[List[str]] = []
    all_pred_tags: List[List[str]] = []

    latencies: List[float] = []

    if cluster_batches and batch_size > 1:
        cache_path = output_path.with_name(f"{output_path.stem}.cluster_cache.json")
        cached_preds: Dict[int, Dict[str, Any]] = {}
        if resume and cache_path.exists():
            try:
                with open(cache_path, "r", encoding="utf-8") as cf:
                    raw_cache = json.load(cf)
                for k, v in raw_cache.items():
                    idx = int(k)
                    if 0 <= idx < total_sentences and len(v.get("tags", [])) == len(sentences[idx][0]):
                        cached_preds[idx] = v
                print(f"-> [RESUME CLUSTER] Đã nạp {len(cached_preds)}/{total_sentences} câu từ {cache_path}.")
            except Exception:
                cached_preds = {}

        uncached_indices = [idx for idx in range(total_sentences) if idx not in cached_preds]
        if uncached_indices:
            local_clusters = cluster_sentence_indices([sentences[idx] for idx in uncached_indices], batch_size)
            pending_batches = [[uncached_indices[i] for i in grp] for grp in local_clusters]
        else:
            pending_batches = []

        pbar = tqdm(
            initial=len(cached_preds),
            total=total_sentences,
            desc="Đang đánh giá LLM (Cluster)",
            unit="câu",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]\n",
        )

        for b_idx, grp in enumerate(pending_batches):
            chunk = [sentences[idx] for idx in grp]
            batch_results = _run_chunk(chunk)
            for j, orig_idx in enumerate(grp):
                pred_tags, item_ms = batch_results[j]
                cached_preds[orig_idx] = {"tags": pred_tags, "ms": item_ms}
            with open(cache_path, "w", encoding="utf-8") as cf:
                json.dump({str(k): v for k, v in cached_preds.items()}, cf, ensure_ascii=False)
            pbar.update(len(grp))
            if delay > 0 and (b_idx + 1) < len(pending_batches):
                time.sleep(delay)
        pbar.close()

        with open(output_path, "w", encoding="utf-8") as out_f:
            for idx, (tokens, true_tags) in enumerate(sentences):
                entry = cached_preds[idx]
                pred_tags = entry["tags"]
                latencies.append(float(entry.get("ms", 0.0)))
                all_tokens.append(tokens)
                all_true_tags.append(true_tags)
                all_pred_tags.append(pred_tags)
                for tok, t_tag, p_tag in zip(tokens, true_tags, pred_tags):
                    out_f.write(f"{tok}\t{t_tag}\t{p_tag}\n")
                out_f.write("\n")
    else:
        resume_idx = 0
        if resume and output_path.exists():
            existing_sents = parse_prediction_file(str(output_path))
            n_check = min(len(existing_sents), total_sentences)
            for idx in range(n_check):
                exp_tokens = sentences[idx][0]
                got_tokens = [tok for tok, _, _ in existing_sents[idx]]
                if got_tokens != exp_tokens:
                    raise ValueError(
                        f"Không thể --resume: câu #{idx} trong '{output_path}' không khớp với '{input_path}'."
                    )
            for sent in existing_sents[:n_check]:
                all_tokens.append([tok for tok, _, _ in sent])
                all_true_tags.append([t_tag for _, t_tag, _ in sent])
                all_pred_tags.append([p_tag for _, _, p_tag in sent])
            resume_idx = n_check
            print(f"-> [RESUME] Đã nạp {resume_idx}/{total_sentences} câu hoàn chỉnh từ {output_path}.")

        file_mode = "a" if resume_idx > 0 else "w"
        if resume_idx < total_sentences:
            needs_sep = False
            if file_mode == "a" and output_path.stat().st_size > 0:
                raw_tail = output_path.read_bytes()[-2:]
                needs_sep = not raw_tail.endswith(b"\n\n")

            # Tiến hành suy luận và ghi file
            with open(output_path, file_mode, encoding="utf-8") as out_f:
                if needs_sep:
                    out_f.write("\n")
                pbar = tqdm(
                    initial=resume_idx,
                    total=total_sentences,
                    desc="Đang đánh giá LLM",
                    unit="câu",
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]\n",
                )
                for start_idx in range(resume_idx, total_sentences, batch_size):
                    chunk = sentences[start_idx : start_idx + batch_size]
                    batch_results = _run_chunk(chunk)

                    for j, (tokens, true_tags) in enumerate(chunk):
                        pred_tags, item_ms = batch_results[j]
                        latencies.append(item_ms)
                        all_tokens.append(tokens)
                        all_true_tags.append(true_tags)
                        all_pred_tags.append(pred_tags)

                        for tok, t_tag, p_tag in zip(tokens, true_tags, pred_tags):
                            out_f.write(f"{tok}\t{t_tag}\t{p_tag}\n")
                        out_f.write("\n")

                    out_f.flush()
                    pbar.update(len(chunk))

                    if delay > 0 and (start_idx + batch_size) < total_sentences:
                        time.sleep(delay)
                pbar.close()

    if latencies:
        avg_latency = sum(latencies) / len(latencies)
    else:
        avg_latency = 0.0
        prev_json = output_path.with_suffix(".json")
        if resume and prev_json.exists():
            try:
                with open(prev_json, "r", encoding="utf-8") as pf:
                    prev_meta = json.load(pf)
                if prev_meta.get("avg_latency_ms"):
                    avg_latency = float(prev_meta["avg_latency_ms"])
            except Exception:
                pass
    print(f"\n[KẾT QUẢ SUY LUẬN]")
    print(f"  • Độ trễ trung bình: {avg_latency:.2f} ms/câu")
    print(f"  • File kết quả đã ghi tại: {output_path}")

    # Đánh giá Span-level F1 bằng seqeval (src/evaluation/metrics.py)
    metrics = compute_span_metrics(all_true_tags, all_pred_tags)
    print(f"\n[SPAN-LEVEL STRICT METRICS (SEQEVAL)]")
    print(f"  • Precision: {metrics['precision']:.4f}")
    print(f"  • Recall   : {metrics['recall']:.4f}")
    print(f"  • F1-score : {metrics['f1']:.4f}")
    print(f"  • Macro F1 : {metrics['macro_f1']:.4f}")
    print(f"\n[BÁO CÁO CHI TIẾT THEO TỪNG THỰC THỂ]:\n")
    print(metrics["report"])

    pred_sents = [
        list(zip(toks, t_tags, p_tags))
        for toks, t_tags, p_tags in zip(all_tokens, all_true_tags, all_pred_tags)
    ]
    err_analysis = analyze_span_errors(pred_sents, max_examples_per_type=5)
    error_counts = err_analysis["counts"]
    error_examples = err_analysis["examples"]

    in_vocab_f1: Optional[float] = None
    oov_f1: Optional[float] = None
    if train_sents is not None:
        train_vocab = {tok.lower() for toks, _ in train_sents for tok in toks}
        oov_res = compute_oov_metrics(pred_sents, train_vocab, lower=True)
        in_vocab_f1 = float(oov_res["in_vocab"]["f1"])
        oov_f1 = float(oov_res["oov"]["f1"])

    data_level = infer_data_level(path_hint=str(input_path))
    default_group, run_tags = build_run_metadata(
        model_family="llm",
        level=data_level,
        extra_tags=[f"shot:{shot_type}", f"provider:{provider}", f"dataset:{dataset}"],
    )

    metrics["avg_latency_ms"] = avg_latency
    metrics["total_samples"] = total_sentences
    metrics["eval_samples"] = total_sentences
    metrics["in_vocab_f1"] = in_vocab_f1
    metrics["oov_f1"] = oov_f1
    metrics["error_counts"] = error_counts
    metrics["error_examples"] = error_examples

    sentence_records = build_sentence_error_records(pred_sents)
    confusion_matrix = compute_token_confusion_matrix(pred_sents)

    llm_payload = {
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "macro_f1": float(metrics["macro_f1"]),
        "in_vocab_f1": in_vocab_f1,
        "oov_f1": oov_f1,
        "per_entity": metrics["per_entity"],
        "error_counts": error_counts,
        "error_examples": error_examples,
        "confusion_matrix": confusion_matrix,
        "avg_latency_ms": float(avg_latency),
        "total_samples": total_sentences,
        "eval_samples": total_sentences,
        "dataset": dataset,
        "data_level": data_level,
        "shot_type": shot_type,
        "provider": provider,
        "model": client.model,
        "batch_size": batch_size,
        "thinking_level": client.thinking_level,
        "dynamic_few_shot": dynamic_few_shot,
        "cluster_batches": cluster_batches,
        "num_examples": num_examples,
        "use_schema": use_schema,
        "strip_underscores": strip_underscores,
        "model_family": "llm",
        "tags": run_tags,
    }

    # Lưu metrics tóm tắt ra file JSON cạnh file predictions
    metrics_json_path = output_path.with_suffix(".json")
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(llm_payload, f, ensure_ascii=False, indent=2)
    print(f"  • Tóm tắt metrics đã lưu tại: {metrics_json_path}\n")

    sent_json_path = output_path.with_name(f"{output_path.stem}_sentences.json")
    with open(sent_json_path, "w", encoding="utf-8") as f:
        json.dump(sentence_records, f, ensure_ascii=False, indent=2)

    if use_wandb:
        wb_run = init_wandb_run(
            project=wandb_project,
            entity=wandb_entity,
            name=wandb_run_name or output_path.stem,
            group=wandb_group or default_group,
            job_type="eval",
            tags=run_tags,
            config={
                "model_family": "llm",
                "provider": provider,
                "model": client.model,
                "dataset": dataset,
                "data_level": data_level,
                "shot_type": shot_type,
                "batch_size": batch_size,
                "thinking_level": client.thinking_level,
                "max_samples": max_samples,
                "total_samples": total_sentences,
                "input_file": str(input_path),
            },
        )
        if wb_run is not None:
            log_final_evaluation(
                wb_run,
                summary_metrics=llm_payload,
                per_entity=metrics["per_entity"],
                error_counts=error_counts,
                error_examples=error_examples,
                sentence_records=sentence_records,
                confusion_matrix=confusion_matrix,
            )
            wb_run.finish()

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Đánh giá mô hình LLM In-Context Learning trên bài toán Vietnamese NER"
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default="data/processed/word/test.conll",
        help="Đường dẫn file dữ liệu CoNLL",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="outputs/llm_predictions.txt",
        help="Đường dẫn lưu kết quả dự đoán (Token True Pred)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="phoner",
        choices=["phoner", "vlsp"],
        help="Tên bộ dữ liệu ('phoner' hoặc 'vlsp')",
    )
    parser.add_argument(
        "--shot_type",
        type=str,
        default="few_shot",
        choices=["few_shot", "zero_shot"],
        help="Chiến lược prompt ('few_shot' hoặc 'zero_shot')",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        choices=["nvidia", "gemini", "groq", "openai", "mock"],
        help=f"Nhà cung cấp LLM (mặc định: tự nhận theo --model hoặc '{DEFAULT_PROVIDER}')",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Tên mô hình (mặc định: '{DEFAULT_MODEL_ID}'; hỗ trợ: {', '.join(AVAILABLE_MODELS.keys())})",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="API Key (nếu không truyền, script tự đọc từ file .env hoặc biến môi trường)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Số câu tối đa cần đánh giá (mặc định: toàn bộ tập dữ liệu)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Thời gian nghỉ (giây) giữa các request để tránh rate-limit",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Số câu gộp chung trong 1 request (mặc định: 1; gợi ý: 10 để nhanh hơn ~10x)",
    )
    parser.add_argument(
        "--train_conll",
        type=str,
        default=None,
        help="File train.conll để tính In-Vocab / OOV F1 (mặc định: tự tìm cùng thư mục input_file)",
    )
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Bật logging kết quả đánh giá LLM lên Weights & Biases",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="vietnamese-ner",
        help="Tên project W&B",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="Username hoặc Team trên W&B (tùy chọn)",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default=None,
        help="Tên run trên W&B (mặc định: tên file output)",
    )
    parser.add_argument(
        "--wandb_group",
        type=str,
        default=None,
        help="Tên group trên W&B (mặc định: llm-<level>)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Tiếp tục chạy từ phần còn lại của --output_file nếu bị ngắt giữa chừng",
    )
    parser.add_argument(
        "--thinking_level",
        type=str,
        default=None,
        choices=["MINIMAL", "LOW", "MEDIUM", "HIGH", "none"],
        help="Mức suy luận cho Gemini/Gemma 4 (VD: Gemma 4 hỗ trợ MINIMAL hoặc HIGH)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Timeout mỗi request (giây, mặc định: 45)",
    )
    parser.add_argument(
        "--dynamic_few_shot",
        action="store_true",
        help="Dùng BM25 truy xuất ví dụ động từ train.conll cho từng câu/batch",
    )
    parser.add_argument(
        "--cluster_batches",
        action="store_true",
        help="Gom nhóm các câu tương đồng vào cùng batch để tăng hiệu quả Dynamic Few-Shot",
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=8,
        help="Số ví dụ few-shot động cho mỗi câu/batch (mặc định: 8)",
    )
    parser.add_argument(
        "--use_schema",
        action="store_true",
        help="Bật responseSchema và tách systemInstruction cho Gemini API",
    )
    parser.add_argument(
        "--keep_underscores",
        action="store_true",
        help="Giữ nguyên dấu '_' trong văn bản gửi LLM (mặc định: tự bỏ '_')",
    )

    args = parser.parse_args()

    run_evaluation(
        input_file=args.input_file,
        output_file=args.output_file,
        dataset=args.dataset,
        shot_type=args.shot_type,
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        max_samples=args.max_samples,
        delay=args.delay,
        batch_size=args.batch_size,
        train_conll=args.train_conll,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=args.wandb_run_name,
        wandb_group=args.wandb_group,
        resume=args.resume,
        thinking_level=args.thinking_level,
        timeout=args.timeout,
        dynamic_few_shot=args.dynamic_few_shot,
        cluster_batches=args.cluster_batches,
        num_examples=args.num_examples,
        use_schema=args.use_schema,
        strip_underscores=not args.keep_underscores,
    )


if __name__ == "__main__":
    main()
