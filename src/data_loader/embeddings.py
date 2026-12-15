from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

try:
    from gensim.models import KeyedVectors, Word2Vec
except ImportError:  # pragma: no cover - fallback khi chưa cài gensim (vd Python 3.14)
    KeyedVectors = Any  # type: ignore[misc,assignment]
    Word2Vec = None

from .conll_dataset import Vocab


class SimpleKeyedVectors:
    """Fallback nhẹ đọc file word2vec dạng text (.txt/.vec) bằng NumPy khi không có gensim."""

    def __init__(self, vectors: np.ndarray, key_to_index: Dict[str, int]):
        self.vectors = vectors
        self.key_to_index = key_to_index
        self.vector_size = int(vectors.shape[1]) if vectors.ndim == 2 else 0

    def __getitem__(self, key: str) -> np.ndarray:
        return self.vectors[self.key_to_index[key]]

    def __contains__(self, key: str) -> bool:
        return key in self.key_to_index

    def __len__(self) -> int:
        return len(self.key_to_index)


def _load_text_word2vec(path: str, filter_vocab: set[str] | None = None) -> SimpleKeyedVectors:
    key_to_index: Dict[str, int] = {}
    rows: List[np.ndarray] = []
    dim: int | None = None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split()
        if len(header) == 2 and header[0].isdigit() and header[1].isdigit():
            dim = int(header[1])
        else:
            f.seek(0)
        for line in f:
            sp = line.find(" ")
            if sp <= 0:
                continue
            word = line[:sp]
            if filter_vocab is not None and word not in filter_vocab and word.lower() not in filter_vocab:
                continue
            parts = line.rstrip().split()
            if len(parts) < 3:
                continue
            if dim is None:
                dim = len(parts) - 1
            if len(parts) != dim + 1:
                continue
            if word in key_to_index:
                continue
            try:
                vec = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue
            idx = len(rows)
            key_to_index[word] = idx
            low = word.lower()
            if low not in key_to_index:
                key_to_index[low] = idx
            rows.append(vec)
    mat = np.vstack(rows) if rows else np.zeros((0, dim or 0), dtype=np.float32)
    return SimpleKeyedVectors(mat, key_to_index)


def load_pretrained(path: str, binary: bool = False, filter_vocab: set[str] | None = None) -> Any:
    """Đọc file .txt/.vec (binary=False) hoặc .bin (binary=True) dạng word2vec."""
    if not binary and filter_vocab is not None:
        return _load_text_word2vec(path, filter_vocab=filter_vocab)
    if Word2Vec is not None:
        return KeyedVectors.load_word2vec_format(path, binary=binary)
    if binary:
        raise ImportError("Cần cài đặt `gensim` để đọc file word2vec dạng binary (.bin).")
    return _load_text_word2vec(path, filter_vocab=filter_vocab)


def train_word2vec(
    sentences: List[List[str]],
    dim: int = 300,
    window: int = 5,
    min_count: int = 2,
    epochs: int = 10,
    sg: int = 1,
    workers: int = 4,
) -> Any:
    """Tự huấn luyện Word2Vec (sg=1: skip-gram). sentences là list các câu đã tách token."""
    if Word2Vec is None:
        raise ImportError("Cần cài đặt `gensim` để chạy train_word2vec.")
    model = Word2Vec(
        sentences=sentences,
        vector_size=dim,
        window=window,
        min_count=min_count,
        sg=sg,
        epochs=epochs,
        workers=workers,
    )
    return model.wv


def build_embedding_matrix(
    vocab: Vocab,
    kv: KeyedVectors | None,
    dim: int = 300,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Tạo ma trận embedding [len(vocab), dim] và tính tỷ lệ bao phủ (coverage).
    - PAD: vector 0.
    - Từ có trong kv: lấy vector pre-trained (thử dạng gốc, rồi lowercase).
    - Từ không có (OOV): khởi tạo đều ngẫu nhiên [-sqrt(3/d), +sqrt(3/d)] (Xavier/He style).
    """
    rng = np.random.default_rng(seed)
    scale = np.sqrt(3.0 / dim)
    mat = rng.uniform(-scale, scale, size=(len(vocab), dim)).astype("float32")
    mat[vocab.pad_id] = 0.0

    hit = 0
    if kv is not None:
        assert kv.vector_size == dim, f"dim mismatch: {kv.vector_size} vs {dim}"
        for tok, idx in vocab.stoi.items():
            if idx in (vocab.pad_id, vocab.unk_id):
                continue
            for cand in (tok, tok.lower()):
                if cand in kv.key_to_index:
                    mat[idx] = kv[cand]
                    hit += 1
                    break

    denom = max(1, len(vocab) - 2)  # trừ PAD và UNK
    stats = {
        "vocab": len(vocab),
        "found": hit,
        "coverage": hit / denom,
    }
    return mat, stats


def inspect_coverage(
    vocab: Vocab,
    kv: KeyedVectors | None,
    top_k: int = 20,
) -> Dict[str, Any]:
    """
    Thống kê tỷ lệ bao phủ của KeyedVectors trên vocab và liệt kê top_k từ OOV thường gặp nhất
    (loại trừ PAD/UNK), kiểm tra cả dạng gốc và lowercase giống build_embedding_matrix.
    """
    hit = 0
    oov_list: List[Tuple[str, int]] = []

    for tok, idx in vocab.stoi.items():
        if idx in (vocab.pad_id, vocab.unk_id):
            continue
        found = False
        if kv is not None:
            for cand in (tok, tok.lower()):
                if cand in kv.key_to_index:
                    found = True
                    break
        if found:
            hit += 1
        else:
            oov_list.append((tok, int(vocab.freq.get(tok, 0))))

    oov_list.sort(key=lambda item: (-item[1], item[0]))
    top_oov = oov_list[: max(0, top_k)]
    denom = max(1, len(vocab) - 2)
    coverage = 0.0 if kv is None else hit / denom
    return {
        "vocab": len(vocab),
        "found": hit,
        "coverage": coverage,
        "oov_count": len(oov_list),
        "top_oov": top_oov,
    }
