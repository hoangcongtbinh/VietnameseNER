from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data_loader.conll_dataset import read_conll
from src.evaluation.wandb_logger import compute_split_stats
import numpy as np


def analyze_split(name: str, path: Path):
    sents = read_conll(path)
    num_sents = len(sents)
    lengths = [len(toks) for toks, _ in sents]
    all_tokens = [tok for toks, _ in sents for tok in toks]
    all_tags = [t for _, ts in sents for t in ts]

    tag_counter = Counter(all_tags)
    entity_tags = {t: c for t, c in tag_counter.items() if t != "O"}
    span_stats = compute_split_stats(sents)
    entity_counts = span_stats["entity_counts"]

    print(f"\n=======================================================")
    print(f"📊 THỐNG KÊ TẬP DỮ LIỆU: {name.upper()} ({path.relative_to(ROOT_DIR)})")
    print(f"=======================================================")
    print(f"• Số câu (Sentences):           {num_sents:,}")
    print(f"• Tổng số token (Tokens):       {len(all_tokens):,}")
    print(f"• Từ vựng duy nhất (Vocab size):{len(set(tok.lower() for tok in all_tokens)):,}")
    print(f"• Độ dài câu trung bình (Mean): {np.mean(lengths):.2f}")
    print(f"• Độ dài câu trung vị (Median): {np.median(lengths):.1f}")
    print(f"• Độ dài câu 95th percentile:   {np.percentile(lengths, 95):.1f}")
    print(f"• Độ dài câu lớn nhất (Max):    {max(lengths)}")
    print(f"• Số câu dài > 100 tokens:      {sum(1 for l in lengths if l > 100)} ({sum(1 for l in lengths if l > 100)/num_sents*100:.2f}%)")

    print(f"\n🏷️  Phân bố nhãn thực thể (Entity Tags - Không tính 'O'):")
    print(f"   Tổng nhãn 'O': {tag_counter['O']:,} ({tag_counter['O']/len(all_tags)*100:.2f}%)")
    for t, c in sorted(entity_tags.items(), key=lambda x: -x[1]):
        pct = c / len(all_tags) * 100
        print(f"   - {t:<28}: {c:>6,} ({pct:>5.2f}%)")

    # Kiểm tra tính hợp lệ BIO
    invalid_transitions = 0
    for toks, tags in sents:
        prev = "O"
        for t in tags:
            if t.startswith("I-") and (prev == "O" or prev[2:] != t[2:]):
                invalid_transitions += 1
            prev = t
    print(f"\n🛡️  Kiểm tra BIO: Số chuyển tiếp I- không hợp lệ = {invalid_transitions}")
    print(f"\n📦 Tổng số thực thể (Entity spans IOB2): {span_stats['num_entities']:,}")
    for ent_type, cnt in sorted(entity_counts.items(), key=lambda x: (-x[1], x[0])):
        print(f"   - {ent_type:<28}: {cnt:>6,}")

    return {
        "sents": num_sents,
        "tokens": len(all_tokens),
        "entities": span_stats["num_entities"],
        "entity_counts": entity_counts,
        "lengths": lengths,
        "tags": tag_counter,
    }


def main():
    print("=== PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA) PHONER_COVID19 ===")
    dataset_stats = {}

    for level in ("word", "syllable"):
        data_dir = ROOT_DIR / "data" / "processed" / level
        if not data_dir.exists():
            continue

        level_stats = {}
        for split in ("train", "dev", "test"):
            split_path = data_dir / f"{split}.conll"
            if not split_path.exists():
                continue
            res = analyze_split(f"{split.capitalize()} ({level}-level)", split_path)
            level_stats[split] = {
                "num_sents": res["sents"],
                "num_tokens": res["tokens"],
                "num_entities": res["entities"],
                "entity_counts": res["entity_counts"],
            }

        if level_stats:
            dataset_stats[level] = level_stats

        # Tính OOV rate của Dev và Test so với Train
        train_path = data_dir / "train.conll"
        if train_path.exists():
            train_sents = read_conll(train_path)
            train_vocab = {t.lower() for toks, _ in train_sents for t in toks}

            for split_name in ("dev", "test"):
                path = data_dir / f"{split_name}.conll"
                if not path.exists():
                    continue
                sents = read_conll(path)
                tokens = [t.lower() for toks, _ in sents for t in toks]
                oov_tokens = [t for t in tokens if t not in train_vocab]
                oov_rate = len(oov_tokens) / max(1, len(tokens)) * 100
                print(f"\n🔍 Tỉ lệ từ ngoài từ vựng (OOV rate) của tập {split_name.capitalize()} ({level}) so với Train:")
                print(f"   {len(oov_tokens):,} / {len(tokens):,} tokens ({oov_rate:.2f}%)")

    out_path = ROOT_DIR / "outputs" / "dataset_stats.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataset_stats, f, ensure_ascii=False, indent=2)
    print(f"\n💾 Đã xuất thống kê dữ liệu đầy đủ tại: {out_path}")


if __name__ == "__main__":
    main()
