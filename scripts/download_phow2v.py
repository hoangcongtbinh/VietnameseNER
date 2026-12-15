"""Tải Pre-trained Vietnamese Word Embeddings 300d (fastText cc.vi.300 hoặc PhoW2V) vào data/embeddings/.

Chế độ mặc định (fasttext) stream trực tiếp cc.vi.300.vec.gz và chỉ giữ các vector thuộc
tập từ vựng của `data/processed/word/train.conll` (kèm ghép trung bình âm tiết cho từ ghép có dấu `_`),
tránh tốn ~4GB ổ cứng và đảm bảo không rò rỉ dữ liệu từ dev/test.
"""

from __future__ import annotations

import argparse
import gzip
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Set

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.data_loader.conll_dataset import read_conll

FASTTEXT_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.vi.300.vec.gz"


def build_fasttext_subset(
    train_conll: str = "data/processed/word/train.conll",
    out_path: str = "data/embeddings/fasttext_vi_300d_phoner.txt",
    url: str = FASTTEXT_URL,
) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Đã có sẵn: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    train_sents = read_conll(train_conll)
    train_words: Set[str] = {tok.lower() for toks, _ in train_sents for tok in toks}
    needed_keys: Set[str] = set(train_words)
    for w in train_words:
        if "_" in w:
            for part in w.split("_"):
                if part:
                    needed_keys.add(part)

    print(f"Train vocab: {len(train_words)} words | Needed lookup keys (+syllables): {len(needed_keys)}")
    print(f"Đang stream {url} ...")

    found: Dict[str, np.ndarray] = {}
    dim = 300
    req = urllib.request.Request(url, headers={"User-Agent": "VietnameseNER-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        with gzip.GzipFile(fileobj=resp) as gz:
            header = gz.readline().decode("utf-8", errors="ignore").strip().split()
            if len(header) == 2 and header[1].isdigit():
                dim = int(header[1])
            line_no = 0
            for raw in gz:
                line_no += 1
                sp = raw.find(b" ")
                if sp <= 0:
                    continue
                word = raw[:sp].decode("utf-8", errors="ignore")
                low = word.lower()
                if low not in needed_keys or low in found:
                    continue
                parts = raw[sp + 1 :].decode("utf-8", errors="ignore").split()
                if len(parts) != dim:
                    continue
                try:
                    found[low] = np.asarray(parts, dtype=np.float32)
                except ValueError:
                    continue
                if len(found) == len(needed_keys):
                    break
                if line_no % 250_000 == 0:
                    print(f"  Đã duyệt {line_no:,} dòng | khớp {len(found)}/{len(needed_keys)} keys...")

    # Tạo vector cho từng từ trong train_words (trực tiếp hoặc trung bình các âm tiết nếu là từ ghép)
    final_vecs: Dict[str, np.ndarray] = {}
    direct_hits = 0
    composed_hits = 0
    for w in sorted(train_words):
        if w in found:
            final_vecs[w] = found[w]
            direct_hits += 1
        elif "_" in w:
            parts = [p for p in w.split("_") if p in found]
            if parts:
                final_vecs[w] = np.mean([found[p] for p in parts], axis=0).astype(np.float32)
                composed_hits += 1

    with open(dest, "w", encoding="utf-8") as f:
        f.write(f"{len(final_vecs)} {dim}\n")
        for w, vec in final_vecs.items():
            vec_str = " ".join(f"{x:.6f}" for x in vec.tolist())
            f.write(f"{w} {vec_str}\n")

    cov = 100.0 * len(final_vecs) / max(1, len(train_words))
    print(
        f"Hoàn tất: {dest} | coverage={len(final_vecs)}/{len(train_words)} ({cov:.2f}%) "
        f"[direct={direct_hits}, syllable-composed={composed_hits}]"
    )
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_conll", default="data/processed/word/train.conll")
    parser.add_argument("--out_path", default="data/embeddings/fasttext_vi_300d_phoner.txt")
    parser.add_argument("--url", default=FASTTEXT_URL)
    args = parser.parse_args()
    build_fasttext_subset(args.train_conll, args.out_path, args.url)
