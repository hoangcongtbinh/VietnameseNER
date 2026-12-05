from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.llm_experiments.run_llm_eval import run_evaluation

SHOT_SHORT_NAMES = {
    "zero_shot": "zeroshot",
    "few_shot": "fewshot",
}


def build_output_path(
    output_dir: Path,
    shot_type: str,
    max_samples: Optional[int],
    batch_size: int,
    thinking_level: Optional[str],
    model: str,
) -> Path:
    """Tạo đường dẫn file output nhất quán theo cấu hình thực nghiệm Gemma 4."""
    model_slug = model.replace("/", "_").replace("-", "_").replace(".", "")
    if "gemma_4_31b" in model_slug:
        model_slug = "gemma4_31b"
    sample_tag = str(max_samples) if (max_samples and max_samples > 0) else "full"
    shot_tag = SHOT_SHORT_NAMES.get(shot_type, shot_type)
    thinking_tag = thinking_level.lower() if (thinking_level and thinking_level.lower() != "none") else "default"
    filename = f"{model_slug}_{sample_tag}_{shot_tag}_batch{batch_size}_{thinking_tag}.txt"
    return output_dir / filename


def run_gemma4_suite(
    input_file: str | Path = "data/processed/word/test.conll",
    output_dir: str | Path = "outputs",
    dataset: str = "phoner",
    model: str = "gemma-4-31b-it",
    provider: str = "gemini",
    api_key: Optional[str] = None,
    strategies: Optional[List[str]] = None,
    batch_size: int = 10,
    max_samples: Optional[int] = 100,
    thinking_level: Optional[str] = "MINIMAL",
    delay: float = 2.0,
    timeout: int = 120,
    resume: bool = False,
    use_wandb: bool = False,
    wandb_project: str = "vietnamese-ner",
    wandb_entity: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Chạy đánh giá Gemma 4 31B theo batch cho các chiến lược zero_shot / few_shot
    và lưu bảng so sánh kết quả.
    """
    if strategies is None:
        strategies = ["zero_shot", "few_shot"]

    resolved_samples: Optional[int] = None if (max_samples is None or max_samples <= 0) else int(max_samples)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict[str, Any]] = {}
    for shot_type in strategies:
        out_path = build_output_path(
            output_dir=out_dir,
            shot_type=shot_type,
            max_samples=resolved_samples,
            batch_size=batch_size,
            thinking_level=thinking_level,
            model=model,
        )
        metrics = run_evaluation(
            input_file=input_file,
            output_file=out_path,
            dataset=dataset,
            shot_type=shot_type,
            provider=provider,
            model=model,
            api_key=api_key,
            max_samples=resolved_samples,
            delay=delay,
            batch_size=batch_size,
            use_wandb=use_wandb,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
            wandb_run_name=out_path.stem,
            resume=resume,
            thinking_level=thinking_level,
            timeout=timeout,
        )
        results[shot_type] = {
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1": float(metrics["f1"]),
            "macro_f1": float(metrics["macro_f1"]),
            "in_vocab_f1": metrics.get("in_vocab_f1"),
            "oov_f1": metrics.get("oov_f1"),
            "avg_latency_ms": float(metrics.get("avg_latency_ms", 0.0)),
            "total_samples": int(metrics.get("total_samples", 0)),
            "output_file": str(out_path),
        }

    # In bảng so sánh nhanh giữa zero_shot và few_shot
    print("\n" + "=" * 78)
    print(f"TỔNG HỢP KẾT QUẢ {model} (batch={batch_size}, thinking={thinking_level})")
    print("=" * 78)
    print(f"{'Chiến lược':<12} {'Samples':>8} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Macro-F1':>10} {'Latency(ms)':>12}")
    print("-" * 78)
    for shot_type, row in results.items():
        print(
            f"{shot_type:<12} {row['total_samples']:>8d} "
            f"{row['precision']:>10.4f} {row['recall']:>10.4f} "
            f"{row['f1']:>10.4f} {row['macro_f1']:>10.4f} {row['avg_latency_ms']:>12.1f}"
        )
    print("=" * 78)

    sample_tag = str(resolved_samples) if resolved_samples else "full"
    thinking_tag = thinking_level.lower() if (thinking_level and thinking_level.lower() != "none") else "default"
    summary_path = out_dir / f"gemma4_31b_{sample_tag}_comparison_batch{batch_size}_{thinking_tag}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": model,
                "provider": provider,
                "dataset": dataset,
                "batch_size": batch_size,
                "thinking_level": thinking_level,
                "max_samples": resolved_samples,
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Đã lưu bảng so sánh tại: {summary_path}\n")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test Gemma 4 31B (batch 10) cho cả chiến lược zero_shot và few_shot."
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default="data/processed/word/test.conll",
        help="Đường dẫn file CoNLL đầu vào (mặc định: data/processed/word/test.conll)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Thư mục lưu kết quả (mặc định: outputs)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="phoner",
        choices=["phoner", "vlsp"],
        help="Bộ dữ liệu prompt (mặc định: phoner)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemma-4-31b-it",
        help="Model ID trên Google AI Studio (mặc định: gemma-4-31b-it)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="gemini",
        choices=["gemini", "mock"],
        help="Provider (mặc định: gemini; dùng mock để test pipeline không tốn API)",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="Gemini API Key (bỏ trống để đọc GEMINI_API_KEY từ .env)",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["zero_shot", "few_shot"],
        choices=["zero_shot", "few_shot"],
        help="Các chiến lược cần chạy (mặc định: zero_shot few_shot)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=10,
        help="Số câu mỗi request (mặc định: 10)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=100,
        help="Số câu tối đa cho mỗi chiến lược (mặc định: 100 để test nhanh; nhập 0 hoặc dùng --full để chạy hết)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Chạy toàn bộ tập dữ liệu (tương đương --max_samples 0)",
    )
    parser.add_argument(
        "--thinking_level",
        type=str,
        default="MINIMAL",
        choices=["MINIMAL", "HIGH", "none"],
        help="Mức thinking cho Gemma 4: MINIMAL (nhanh, tiết kiệm TPM), HIGH (suy luận sâu), hoặc none",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Thời gian nghỉ giữa các request (giây, mặc định: 2.0)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout mỗi request (giây, mặc định: 120)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Nối tiếp từ file kết quả đã chạy dở",
    )
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Log kết quả lên Weights & Biases",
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
        help="Entity W&B (tùy chọn)",
    )

    args = parser.parse_args()
    max_samples = 0 if args.full else args.max_samples

    run_gemma4_suite(
        input_file=args.input_file,
        output_dir=args.output_dir,
        dataset=args.dataset,
        model=args.model,
        provider=args.provider,
        api_key=args.api_key,
        strategies=args.strategies,
        batch_size=args.batch_size,
        max_samples=max_samples,
        thinking_level=args.thinking_level,
        delay=args.delay,
        timeout=args.timeout,
        resume=args.resume,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )


if __name__ == "__main__":
    main()
