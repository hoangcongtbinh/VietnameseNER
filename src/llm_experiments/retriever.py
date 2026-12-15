from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple


def tokens_to_natural_text(tokens: Sequence[str]) -> str:
    """Chuyển danh sách token CoNLL (có thể chứa '_') thành câu tiếng Việt tự nhiên."""
    if not tokens:
        return ""
    joined = " ".join(tok.replace("_", " ") for tok in tokens)
    normalized = unicodedata.normalize("NFC", joined)
    return re.sub(r"\s+", " ", normalized).strip()


def _tokenize_for_retrieval(tokens: Sequence[str]) -> List[str]:
    """Tách từ thường hóa NFC cho truy xuất BM25 / TF-IDF."""
    text = tokens_to_natural_text(tokens).lower()
    return text.split() if text else []


def bio_to_entities(tokens: Sequence[str], tags: Sequence[str]) -> List[Dict[str, str]]:
    """Trích xuất danh sách thực thể từ chuỗi nhãn IOB2 sang dạng JSON tự nhiên."""
    entities: List[Dict[str, str]] = []
    n = min(len(tokens), len(tags))
    i = 0
    while i < n:
        tag = tags[i]
        if tag.startswith("B-") or tag.startswith("I-"):
            label = tag[2:]
            start = i
            i += 1
            while i < n and tags[i] == f"I-{label}":
                i += 1
            end = i
            ent_text = tokens_to_natural_text(tokens[start:end])
            if ent_text:
                entry: Dict[str, str] = {"entity": ent_text, "label": label}
                if label in {"AGE", "PATIENT_ID", "DATE"} and len(ent_text) <= 4:
                    ctx_start = max(0, start - 1)
                    ctx_end = min(n, end + 1)
                    ctx_text = tokens_to_natural_text(tokens[ctx_start:ctx_end])
                    if ctx_text:
                        entry["context"] = ctx_text
                entities.append(entry)
        else:
            i += 1
    return entities


class BM25ExampleRetriever:
    """Bộ truy xuất ví dụ few-shot động từ tập train bằng BM25."""

    def __init__(
        self,
        train_sentences: Sequence[Tuple[List[str], List[str]]],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self.examples: List[Dict[str, Any]] = []
        self.doc_lens: List[int] = []
        self.idf: Dict[str, float] = {}
        self.inverted_index: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

        df: Counter[str] = Counter()
        for doc_idx, (tokens, tags) in enumerate(train_sentences):
            self.examples.append(
                {
                    "text": tokens_to_natural_text(tokens),
                    "entities": bio_to_entities(tokens, tags),
                }
            )
            words = _tokenize_for_retrieval(tokens)
            self.doc_lens.append(len(words))
            tf_counts = Counter(words)
            for term, tf in tf_counts.items():
                self.inverted_index[term].append((doc_idx, tf))
                df[term] += 1

        num_docs = len(self.examples)
        self.avgdl = (sum(self.doc_lens) / num_docs) if num_docs > 0 else 1.0
        if self.avgdl <= 0:
            self.avgdl = 1.0

        for term, doc_freq in df.items():
            self.idf[term] = math.log((num_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)

    def _score_indices(self, query_tokens: Sequence[str], limit: int) -> List[int]:
        num_docs = len(self.examples)
        if num_docs == 0:
            return []

        q_words = _tokenize_for_retrieval(query_tokens)
        scores: Dict[int, float] = defaultdict(float)

        for term in q_words:
            postings = self.inverted_index.get(term)
            if not postings:
                continue
            idf_val = self.idf[term]
            for doc_idx, tf in postings:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf_val * (tf * (self.k1 + 1.0)) / denom

        if not scores:
            return list(range(min(limit, num_docs)))

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        result = [doc_idx for doc_idx, _ in ranked[:limit]]
        if len(result) < min(limit, num_docs):
            seen = set(result)
            for idx in range(num_docs):
                if idx not in seen:
                    result.append(idx)
                    if len(result) >= min(limit, num_docs):
                        break
        return result

    def retrieve(self, query_tokens: Sequence[str], top_k: int = 6) -> List[Dict[str, Any]]:
        """Truy xuất top_k ví dụ gần nhất cho một câu."""
        if top_k <= 0 or not self.examples:
            return []
        indices = self._score_indices(query_tokens, limit=top_k)
        return [self.examples[i] for i in indices]

    def retrieve_for_batch(
        self,
        batch_tokens_list: Sequence[Sequence[str]],
        top_k: int = 8,
    ) -> List[Dict[str, Any]]:
        """Truy xuất top_k ví dụ đại diện không trùng lặp cho cả batch câu (round-robin)."""
        if top_k <= 0 or not self.examples or not batch_tokens_list:
            return []

        per_query_limit = max(top_k * 2, 10)
        ranked_lists = [
            self._score_indices(toks, limit=per_query_limit) for toks in batch_tokens_list
        ]

        selected: List[int] = []
        seen: set[int] = set()
        pos = 0
        while len(selected) < top_k:
            added_in_round = False
            for ranked in ranked_lists:
                while pos < len(ranked) and ranked[pos] in seen:
                    # Tìm phần tử chưa chọn đầu tiên từ vị trí hiện tại
                    break
                for cand in ranked:
                    if cand not in seen:
                        seen.add(cand)
                        selected.append(cand)
                        added_in_round = True
                        break
                if len(selected) >= top_k:
                    break
            if not added_in_round:
                break
            pos += 1

        return [self.examples[i] for i in selected]


def cluster_sentence_indices(
    sentences: Sequence[Tuple[List[str], List[str]]],
    batch_size: int,
) -> List[List[int]]:
    """
    Gom nhóm các câu tương đồng theo TF-IDF cosine để tạo các batch đồng nhất ngữ cảnh.
    Bảo toàn toàn bộ chỉ số 0..N-1 đúng 1 lần và có tính xác định (deterministic).
    """
    n = len(sentences)
    if n == 0:
        return []
    if batch_size <= 1:
        return [[i] for i in range(n)]

    docs_words = [_tokenize_for_retrieval(toks) for toks, _ in sentences]
    df: Counter[str] = Counter()
    for words in docs_words:
        for term in set(words):
            df[term] += 1

    idf = {term: math.log((n + 1.0) / (freq + 1.0)) + 1.0 for term, freq in df.items()}

    doc_vectors: List[Dict[str, float]] = []
    inverted_index: Dict[str, List[Tuple[int, float]]] = defaultdict(list)

    for idx, words in enumerate(docs_words):
        tf = Counter(words)
        vec = {term: (1.0 + math.log(cnt)) * idf[term] for term, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            vec = {term: v / norm for term, v in vec.items()}
        doc_vectors.append(vec)
        for term, weight in vec.items():
            inverted_index[term].append((idx, weight))

    unassigned = [True] * n
    batches: List[List[int]] = []
    next_seed = 0

    while next_seed < n:
        while next_seed < n and not unassigned[next_seed]:
            next_seed += 1
        if next_seed >= n:
            break

        seed = next_seed
        unassigned[seed] = False
        batch = [seed]

        scores: Dict[int, float] = defaultdict(float)
        for term, s_weight in doc_vectors[seed].items():
            for cand_idx, c_weight in inverted_index[term]:
                if unassigned[cand_idx]:
                    scores[cand_idx] += s_weight * c_weight

        if scores:
            ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
            for cand_idx, _ in ranked[: batch_size - 1]:
                unassigned[cand_idx] = False
                batch.append(cand_idx)

        # Nếu chưa đủ batch_size (do không có từ chung), lấy thêm các câu chưa gán đầu tiên
        if len(batch) < batch_size:
            for idx in range(seed + 1, n):
                if unassigned[idx]:
                    unassigned[idx] = False
                    batch.append(idx)
                    if len(batch) == batch_size:
                        break

        batches.append(batch)

    return batches
