import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_oov import compute_oov_metrics, parse_prediction_file
from src.data_loader.conll_dataset import read_conll
from src.evaluation.metrics import evaluate_prediction_file


def collect_experiment_results(
    checkpoints_dir: str | Path = "checkpoints",
    train_conll: str | Path | None = "data/processed/word/train.conll",
) -> List[Dict[str, Any]]:
    root = Path(checkpoints_dir)
    if not root.exists():
        return []

    train_vocab = None
    if train_conll is not None and Path(train_conll).exists():
        train_sents = read_conll(train_conll)
        train_vocab = {tok.lower() for toks, _ in train_sents for tok in toks}

    results: List[Dict[str, Any]] = []
    for pred_file in sorted(root.rglob("test_pred.tsv")):
        run_dir = pred_file.parent
        run_name = str(run_dir.relative_to(root))
        eval_metrics = evaluate_prediction_file(pred_file)

        metrics_json_path = run_dir / "metrics.json"
        saved_meta: Dict[str, Any] = {}
        if metrics_json_path.exists():
            with open(metrics_json_path, "r", encoding="utf-8") as f:
                saved_meta = json.load(f)

        entry: Dict[str, Any] = {
            "model": run_name,
            "precision": eval_metrics["precision"],
            "recall": eval_metrics["recall"],
            "f1": eval_metrics["f1"],
            "macro_f1": eval_metrics["macro_f1"],
            "best_dev_f1": saved_meta.get("best_dev_f1"),
            "avg_latency_ms": saved_meta.get("avg_latency_ms"),
            "per_entity": eval_metrics["per_entity"],
        }

        cfg_train_path = saved_meta.get("cfg", {}).get("data", {}).get("train")
        cur_vocab = train_vocab
        if cfg_train_path and Path(cfg_train_path).exists():
            cfg_sents = read_conll(cfg_train_path)
            cur_vocab = {tok.lower() for toks, _ in cfg_sents for tok in toks}

        if cur_vocab is not None:
            pred_sents = parse_prediction_file(pred_file)
            oov_res = compute_oov_metrics(pred_sents, cur_vocab, lower=True)
            entry["in_vocab_f1"] = oov_res["in_vocab"]["f1"]
            entry["oov_f1"] = oov_res["oov"]["f1"]

        results.append(entry)

    return results


def format_markdown_table(results: List[Dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Dev F1",
        "Test P",
        "Test R",
        "Test F1",
        "Macro F1",
        "In-Vocab F1",
        "OOV F1",
        "Latency (ms/sent)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    def fmt_pct(val: Any) -> str:
        if val is None:
            return "-"
        return f"{float(val) * 100:.2f}%"

    def fmt_ms(val: Any) -> str:
        if val is None:
            return "-"
        return f"{float(val):.3f}"

    for r in results:
        row = [
            str(r["model"]),
            fmt_pct(r.get("best_dev_f1")),
            fmt_pct(r.get("precision")),
            fmt_pct(r.get("recall")),
            fmt_pct(r.get("f1")),
            fmt_pct(r.get("macro_f1")),
            fmt_pct(r.get("in_vocab_f1")),
            fmt_pct(r.get("oov_f1")),
            fmt_ms(r.get("avg_latency_ms")),
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints_dir", default="checkpoints")
    parser.add_argument("--train_conll", default="data/processed/word/train.conll")
    parser.add_argument("--out_json", default="outputs/comparison_metrics.json")
    parser.add_argument("--out_md", default="outputs/comparison_table.md")
    args = parser.parse_args()

    results = collect_experiment_results(args.checkpoints_dir, args.train_conll)
    table_md = format_markdown_table(results)
    print(table_md)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(table_md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
