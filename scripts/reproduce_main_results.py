"""Render the report's main tables from saved evaluation metrics."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEST_SENTENCES = 3000
GOLD_ENTITIES = 11735
LLM_PREFIX = "llm_predictions_gemini35_flash_lite_"

# Report label, model ID in evaluate_all.py, historical aliases, level, batch size.
RUNS = (
    ("phobert_word_crf_best", "phobert_word_crf_best", (), "word", 16),
    ("xlmr_syllable_crf", "xlmr_syllable_crf", (), "syllable", 16),
    ("xlmr_syllable_linear", "xlmr_syllable_linear", (), "syllable", 16),
    ("bilstm_dropout_05", "bilstm_dropout_05", ("bilstm_crf",), "word", 32),
    ("llm_dynamic_fewshot", LLM_PREFIX + "fewshot_dynamic_cluster_batch10_full", (), "word", 10),
    ("llm_fewshot_full", LLM_PREFIX + "fewshot_full", (), "word", 10),
    ("llm_zeroshot_full", LLM_PREFIX + "zeroshot_full", (), "word", 10),
)
ENTITY_TYPES = (
    "AGE", "DATE", "GENDER", "JOB", "LOCATION", "NAME", "ORGANIZATION",
    "PATIENT_ID", "SYMPTOM_AND_DISEASE", "TRANSPORTATION",
)


def markdown_table(headers, rows):
    def line(cells):
        return "| " + " | ".join(cells) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def percent(value):
    return f"{value:.2%}"


def render_tables(results, *, archived):
    by_model = {row["model"]: row for row in results}
    overview = []
    per_entity_results = {}
    for label, run_id, aliases, level, batch_size in RUNS:
        candidates = (run_id, *aliases) if archived else (run_id,)
        result = next((by_model[key] for key in candidates if key in by_model), None)
        if result is None:
            raise ValueError(f"Thiếu kết quả cho {run_id}.")
        if result["eval_samples"] != TEST_SENTENCES or result["data_level"] != level:
            raise ValueError(f"{run_id} phải có đủ {TEST_SENTENCES} câu Test ở mức {level}.")

        scores = [result[key] for key in ("f1", "macro_f1", "in_vocab_f1", "oov_f1")]
        if any(score is None for score in scores):
            raise ValueError(f"{run_id} thiếu điểm F1. Khi đánh giá lại, cần cả tập train word và syllable.")
        params = result.get("num_params")
        params_text = f"{params / 1e6:.2f}M" if params is not None else "—"
        if archived and label == "bilstm_dropout_05" and params is None:
            # The original BiLSTM metrics omitted the parameter count. Use the report's value.
            params_text = "4.24M"
        latency = result["avg_latency_ms"]
        overview.append([
            label, *(percent(score) for score in scores),
            params_text, str(batch_size), f"{latency:.2f}" if latency is not None else "—",
        ])
        per_entity_results[label] = result

    overview_headers = [
        "Mô hình", "Micro-F1", "Macro-F1", "In-Vocab F1", "OOV F1",
        "Tham số", "Cỡ lô (câu)", "Độ trễ (ms/câu)",
    ]
    # The report's per-entity table uses the CRF result in the XLM-R column.
    del per_entity_results["xlmr_syllable_linear"]
    entity_rows = []
    total_support = 0
    for entity in ENTITY_TYPES:
        scores = [row["per_entity"][entity] for row in per_entity_results.values()]
        support = scores[0]["support"]
        if any(score["support"] != support for score in scores):
            raise ValueError(f"Số thực thể chuẩn của nhãn {entity} không khớp giữa các lượt chạy.")
        total_support += support
        entity_rows.append([entity, str(support), *(percent(score["f1"]) for score in scores)])
    if total_support != GOLD_ENTITIES:
        raise ValueError(f"Tập Test PhoNER_COVID19 phải có {GOLD_ENTITIES} thực thể chuẩn.")
    macro = [percent(row["macro_f1"]) for row in per_entity_results.values()]
    entity_rows.append(["Macro-F1", str(total_support), *macro])
    return (
        markdown_table(overview_headers, overview),
        markdown_table(["Loại thực thể", "Số mẫu", *per_entity_results], entity_rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, help="JSON mới từ scripts/evaluate_all.py")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/reproduced"))
    args = parser.parse_args()
    metrics_path = args.metrics or ROOT / "outputs/comparison_metrics.json"
    try:
        results = json.loads(metrics_path.read_text(encoding="utf-8"))
        overview, entities = render_tables(results, archived=args.metrics is None)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"{metrics_path} — {error}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, table in (("main_results.md", overview), ("per_entity_f1.md", entities)):
        path = args.out_dir / filename
        path.write_text(table + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
