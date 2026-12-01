from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple
import torch
from torch.utils.data import DataLoader, Dataset

from .conll_dataset import Sentence, normalize_text


IGNORE_INDEX = -100


def align_tokens_and_tags(
    tokens: Sequence[str],
    tags: Sequence[str] | None,
    tokenizer: Any,
    tag_to_id: Dict[str, int],
    max_seq_len: int = 256,
    lower_words: bool = False,
) -> Dict[str, Any]:
    if tags is not None and len(tokens) != len(tags):
        raise ValueError(f"len(tokens) ({len(tokens)}) != len(tags) ({len(tags)})")

    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        bos_id = getattr(tokenizer, "cls_token_id", 0)
    eos_id = getattr(tokenizer, "sep_token_id", None)
    if eos_id is None:
        eos_id = getattr(tokenizer, "eos_token_id", 2)
    unk_id = getattr(tokenizer, "unk_token_id", 3)

    max_subwords = max(1, max_seq_len - 2)

    input_ids: List[int] = [int(bos_id)]
    subword_labels: List[int] = [IGNORE_INDEX]
    first_subword_indices: List[int] = []
    word_tag_ids: List[int] = []
    aligned_tokens: List[str] = []

    default_tag_id = tag_to_id.get("O", 0)

    for idx, raw_tok in enumerate(tokens):
        tok = normalize_text(raw_tok)
        if not tok:
            continue
        query_tok = tok.lower() if lower_words else tok

        piece_ids: List[int] = []
        if hasattr(tokenizer, "encode"):
            try:
                piece_ids = list(tokenizer.encode(query_tok, add_special_tokens=False))
            except TypeError:
                piece_ids = list(tokenizer.encode(query_tok))
        elif hasattr(tokenizer, "tokenize") and hasattr(tokenizer, "convert_tokens_to_ids"):
            pieces = tokenizer.tokenize(query_tok)
            piece_ids = list(tokenizer.convert_tokens_to_ids(pieces))

        if not piece_ids:
            piece_ids = [int(unk_id)]

        remaining = (1 + max_subwords) - len(input_ids)
        if remaining <= 0:
            break
        if len(piece_ids) > remaining:
            piece_ids = piece_ids[:remaining]

        first_pos = len(input_ids)
        first_subword_indices.append(first_pos)
        aligned_tokens.append(raw_tok)

        if tags is not None:
            tag_id = int(tag_to_id.get(tags[idx], default_tag_id))
        else:
            tag_id = int(default_tag_id)
        word_tag_ids.append(tag_id)

        input_ids.extend(int(pid) for pid in piece_ids)
        subword_labels.append(tag_id)
        if len(piece_ids) > 1:
            subword_labels.extend([IGNORE_INDEX] * (len(piece_ids) - 1))

    input_ids.append(int(eos_id))
    subword_labels.append(IGNORE_INDEX)
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": subword_labels,
        "first_subword_indices": first_subword_indices,
        "word_tags": word_tag_ids,
        "word_count": len(first_subword_indices),
        "tokens": aligned_tokens,
    }


class TransformerNERDataset(Dataset):
    def __init__(
        self,
        sents: Sequence[Sentence],
        tokenizer: Any,
        tag_to_id: Dict[str, int],
        max_seq_len: int = 256,
        lower_words: bool = False,
    ) -> None:
        self.samples: List[Dict[str, Any]] = []
        for tokens, tags in sents:
            if not tokens:
                continue
            item = align_tokens_and_tags(
                tokens=tokens,
                tags=tags,
                tokenizer=tokenizer,
                tag_to_id=tag_to_id,
                max_seq_len=max_seq_len,
                lower_words=lower_words,
            )
            if item["word_count"] > 0:
                self.samples.append(item)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def make_transformer_collate(
    pad_token_id: int = 1,
    pad_tag_id: int = 0,
    ignore_index: int = IGNORE_INDEX,
) -> Callable[[List[Dict[str, Any]]], Dict[str, torch.Tensor]]:
    def collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        B = len(batch)
        sub_lens = [len(x["input_ids"]) for x in batch]
        word_lens = [int(x["word_count"]) for x in batch]
        S = max(max(sub_lens, default=1), 1)
        W = max(max(word_lens, default=1), 1)

        input_ids = torch.full((B, S), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((B, S), dtype=torch.long)
        labels = torch.full((B, S), ignore_index, dtype=torch.long)
        first_subword_idx = torch.zeros((B, W), dtype=torch.long)
        word_tags = torch.full((B, W), pad_tag_id, dtype=torch.long)
        word_lengths = torch.tensor(word_lens, dtype=torch.long)

        for i, item in enumerate(batch):
            sl = len(item["input_ids"])
            wl = int(item["word_count"])
            if sl > 0:
                input_ids[i, :sl] = torch.tensor(item["input_ids"], dtype=torch.long)
                attention_mask[i, :sl] = torch.tensor(item["attention_mask"], dtype=torch.long)
                labels[i, :sl] = torch.tensor(item["labels"], dtype=torch.long)
            if wl > 0:
                first_subword_idx[i, :wl] = torch.tensor(item["first_subword_indices"], dtype=torch.long)
                word_tags[i, :wl] = torch.tensor(item["word_tags"], dtype=torch.long)

        word_mask = torch.arange(W).unsqueeze(0) < word_lengths.unsqueeze(1)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "first_subword_idx": first_subword_idx,
            "tags": word_tags,
            "mask": word_mask,
            "lengths": word_lengths,
        }

    return collate


def make_transformer_loader(
    ds: TransformerNERDataset,
    batch_size: int,
    shuffle: bool,
    pad_token_id: int = 1,
    pad_tag_id: int = 0,
) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=make_transformer_collate(pad_token_id=pad_token_id, pad_tag_id=pad_tag_id),
    )
