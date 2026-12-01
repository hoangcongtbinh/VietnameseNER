import argparse
import json
import sys
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_oov import compute_oov_metrics, parse_prediction_file
from src.data_loader.conll_dataset import read_conll
from src.evaluation.metrics import compute_span_metrics
from src.evaluation.wandb_logger import infer_data_level
from src.llm_experiments.error_analysis import PHONER_LABELS, analyze_span_errors


def _load_vocab(path: Optional[str | Path], cache: Dict[str, AbstractSet[str]]) -> Optional[AbstractSet[str]]:
    if path is None:
        return None
    p = Path(path)
    key = str(p.resolve()) if p.exists() else str(p)
    if key in cache:
        return cache[key]
    if not p.exists():
        return None
    sents = read_conll(p)
    vocab = {tok.lower() for toks, _ in sents for tok in toks}
    cache[key] = vocab
    return vocab


def _resolve_vocab_for_level(
    level: str,
    cfg_train_path: Optional[str | Path],
    word_train_conll: Optional[str | Path],
    syllable_train_conll: Optional[str | Path],
    cache: Dict[str, AbstractSet[str]],
) -> Optional[AbstractSet[str]]:
    if cfg_train_path:
        vocab = _load_vocab(cfg_train_path, cache)
        if vocab is not None:
            return vocab
    if level == "syllable":
        vocab = _load_vocab(syllable_train_conll, cache)
        if vocab is not None:
            return vocab
    return _load_vocab(word_train_conll, cache)


def _evaluate_pred_sents(
    pred_sents: List[List[tuple[str, str, str]]],
) -> Dict[str, Any]:
    y_true = [[t for _, t, _ in sent] for sent in pred_sents]
    y_pred = [[p for _, _, p in sent] for sent in pred_sents]
    return compute_span_metrics(y_true, y_pred)


def collect_experiment_results(
    checkpoints_dir: str | Path = "checkpoints",
    train_conll: str | Path | None = "data/processed/word/train.conll",
    llm_outputs_dir: str | Path | None = None,
    syllable_train_conll: str | Path | None = "data/processed/syllable/train.conll",
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    root = Path(checkpoints_dir)
    vocab_cache: Dict[str, AbstractSet[str]] = {}
    if max_samples is not None and max_samples <= 0:
        max_samples = None

    results: List[Dict[str, Any]] = []
    if root.exists():
        for pred_file in sorted(root.rglob("test_pred.tsv")):
            run_dir = pred_file.parent
            run_name = str(run_dir.relative_to(root))
            pred_sents = parse_prediction_file(str(pred_file))
            if max_samples is not None:
                pred_sents = pred_sents[:max_samples]
            eval_metrics = _evaluate_pred_sents(pred_sents)

            metrics_json_path = run_dir / "metrics.json"
            saved_meta: Dict[str, Any] = {}
            if metrics_json_path.exists():
                with open(metrics_json_path, "r", encoding="utf-8") as f:
                    saved_meta = json.load(f)

            data_level = str(
                saved_meta.get("data_level")
                or infer_data_level(saved_meta.get("cfg", {}).get("data"), path_hint=run_name)
            )
            err_analysis = analyze_span_errors(pred_sents, max_examples_per_type=5)
            use_saved_errors = max_samples is None
            entry: Dict[str, Any] = {
                "model": run_name,
                "data_level": data_level,
                "eval_samples": len(pred_sents),
                "precision": eval_metrics["precision"],
                "recall": eval_metrics["recall"],
                "f1": eval_metrics["f1"],
                "macro_f1": eval_metrics["macro_f1"],
                "best_dev_f1": saved_meta.get("best_dev_f1"),
                "avg_latency_ms": saved_meta.get("avg_latency_ms"),
                "train_time_sec": saved_meta.get("train_time_sec"),
                "num_params": saved_meta.get("num_params"),
                "per_entity": eval_metrics["per_entity"],
                "error_counts": (saved_meta.get("error_counts") if use_saved_errors else None)
                or err_analysis["counts"],
                "error_examples": (saved_meta.get("error_examples") if use_saved_errors else None)
                or err_analysis["examples"],
            }

            cfg_train_path = saved_meta.get("cfg", {}).get("data", {}).get("train")
            cur_vocab = _resolve_vocab_for_level(
                level=data_level,
                cfg_train_path=cfg_train_path,
                word_train_conll=train_conll,
                syllable_train_conll=syllable_train_conll,
                cache=vocab_cache,
            )
            if cur_vocab is not None:
                oov_res = compute_oov_metrics(pred_sents, cur_vocab, lower=True)
                entry["in_vocab_f1"] = oov_res["in_vocab"]["f1"]
                entry["oov_f1"] = oov_res["oov"]["f1"]

            results.append(entry)

    if llm_outputs_dir is not None and Path(llm_outputs_dir).exists():
        for pred_file in sorted(Path(llm_outputs_dir).glob("llm_predictions_*.txt")):
            pred_sents = parse_prediction_file(str(pred_file))
            if max_samples is not None:
                pred_sents = pred_sents[:max_samples]
            eval_metrics = _evaluate_pred_sents(pred_sents)

            meta_path = pred_file.with_suffix(".json")
            saved_meta = {}
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    saved_meta = json.load(f)

            data_level = str(
                saved_meta.get("data_level")
                or infer_data_level(path_hint=pred_file.stem)
            )
            err_analysis = analyze_span_errors(pred_sents, max_examples_per_type=5)
            use_saved_errors = max_samples is None
            entry = {
                "model": pred_file.stem,
                "data_level": data_level,
                "eval_samples": len(pred_sents),
                "precision": eval_metrics["precision"],
                "recall": eval_metrics["recall"],
                "f1": eval_metrics["f1"],
                "macro_f1": eval_metrics["macro_f1"],
                "best_dev_f1": None,
                "avg_latency_ms": saved_meta.get("avg_latency_ms"),
                "train_time_sec": None,
                "num_params": None,
                "per_entity": eval_metrics["per_entity"],
                "error_counts": (saved_meta.get("error_counts") if use_saved_errors else None)
                or err_analysis["counts"],
                "error_examples": (saved_meta.get("error_examples") if use_saved_errors else None)
                or err_analysis["examples"],
            }
            cur_vocab = _resolve_vocab_for_level(
                level=data_level,
                cfg_train_path=None,
                word_train_conll=train_conll,
                syllable_train_conll=syllable_train_conll,
                cache=vocab_cache,
            )
            if cur_vocab is not None:
                oov_res = compute_oov_metrics(pred_sents, cur_vocab, lower=True)
                entry["in_vocab_f1"] = oov_res["in_vocab"]["f1"]
                entry["oov_f1"] = oov_res["oov"]["f1"]
            results.append(entry)

    return results


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "-"
    return f"{float(val) * 100:.2f}%"


def _fmt_ms(val: Any) -> str:
    if val is None:
        return "-"
    return f"{float(val):.3f}"


def _fmt_params(val: Any) -> str:
    if val is None:
        return "-"
    n = float(val)
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(int(n))


def _fmt_time(val: Any) -> str:
    if val is None:
        return "-"
    sec = float(val)
    if sec >= 60.0:
        mins = int(sec // 60)
        rem = sec - mins * 60
        return f"{mins}m {rem:.0f}s"
    return f"{sec:.1f}s"


def format_markdown_table(results: List[Dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Level",
        "Samples",
        "Dev F1",
        "Test P",
        "Test R",
        "Test F1",
        "Macro F1",
        "In-Vocab F1",
        "OOV F1",
        "Params",
        "Train Time",
        "Latency (ms/sent)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for r in results:
        row = [
            str(r["model"]),
            str(r.get("data_level") or "-"),
            str(r["eval_samples"]) if r.get("eval_samples") is not None else "-",
            _fmt_pct(r.get("best_dev_f1")),
            _fmt_pct(r.get("precision")),
            _fmt_pct(r.get("recall")),
            _fmt_pct(r.get("f1")),
            _fmt_pct(r.get("macro_f1")),
            _fmt_pct(r.get("in_vocab_f1")),
            _fmt_pct(r.get("oov_f1")),
            _fmt_params(r.get("num_params")),
            _fmt_time(r.get("train_time_sec")),
            _fmt_ms(r.get("avg_latency_ms")),
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def format_per_entity_markdown_table(results: List[Dict[str, Any]]) -> str:
    observed = {
        ent
        for r in results
        for ent in (r.get("per_entity") or {}).keys()
    }
    ordered_entities = [e for e in PHONER_LABELS if e in observed]
    ordered_entities.extend(sorted(observed - set(ordered_entities)))

    headers = ["Model", "Level", "Samples"] + ordered_entities + ["Macro F1"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for r in results:
        pe = r.get("per_entity") or {}
        row = [
            str(r["model"]),
            str(r.get("data_level") or "-"),
            str(r["eval_samples"]) if r.get("eval_samples") is not None else "-",
        ]
        for ent in ordered_entities:
            val = pe.get(ent, {}).get("f1") if isinstance(pe.get(ent), dict) else None
            row.append(_fmt_pct(val))
        row.append(_fmt_pct(r.get("macro_f1")))
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tổng hợp kết quả đánh giá NER (tổng quan + F1 theo từng loại thực thể)."
    )
    parser.add_argument("--checkpoints_dir", default="checkpoints")
    parser.add_argument("--llm_outputs_dir", default="outputs")
    parser.add_argument("--train_conll", default="data/processed/word/train.conll")
    parser.add_argument("--syllable_train_conll", default="data/processed/syllable/train.conll")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Giới hạn N câu đầu tiên cho mọi mô hình (VD: 200 để so sánh công bằng với LLM)",
    )
    parser.add_argument("--out_json", default="outputs/comparison_metrics.json")
    parser.add_argument("--out_md", default="outputs/comparison_table.md")
    parser.add_argument("--out_per_entity_md", default="outputs/per_entity_f1_table.md")
    args = parser.parse_args()

    results = collect_experiment_results(
        args.checkpoints_dir,
        args.train_conll,
        llm_outputs_dir=args.llm_outputs_dir,
        syllable_train_conll=args.syllable_train_conll,
        max_samples=args.max_samples,
    )
    table_md = format_markdown_table(results)
    per_entity_md = format_per_entity_markdown_table(results)

    print("## Overall Comparison")
    print(table_md)
    print("\n## Per-Entity F1 Comparison")
    print(per_entity_md)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(
        table_md + "\n\n## Per-Entity F1 Comparison\n\n" + per_entity_md + "\n",
        encoding="utf-8",
    )

    if args.out_per_entity_md:
        out_pe = Path(args.out_per_entity_md)
        out_pe.parent.mkdir(parents=True, exist_ok=True)
        out_pe.write_text(per_entity_md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
