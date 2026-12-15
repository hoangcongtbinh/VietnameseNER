from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import unicodedata
from collections import Counter

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from torch.utils.data import DataLoader, Dataset

from .augmentation import ORTH_FEAT_DIM, extract_orth_features

Sentence = Tuple[List[str], List[str]]  # (tokens, tags)
PAD, UNK = "<PAD>", "<UNK>"


def normalize_text(s: str) -> str:
    """Chuẩn hóa Unicode NFC + bỏ khoảng trắng thừa."""
    return unicodedata.normalize("NFC", s).strip()


_ABBREV_RE = re.compile(
    r"(?:^|\s)(?:TP|TX|TT|BS|TS|ThS|GS|PGS|Mr|Mrs|Ms|Dr|St|No|P|Q|H|X|[A-ZÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ])\.$"
)
_SENT_SPLIT_RE = re.compile(
    r"(?<=[.!?…])\s+(?=[A-ZÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ0-9\"“‘(\[])"
)


def split_vietnamese_sentences(text: str) -> List[str]:
    """
    Tách đoạn văn tiếng Việt thành danh sách các câu đơn,
    tránh cắt nhầm tên viết tắt (N.V.V., TP. HCM, BS., TS., ...).
    """
    text = normalize_text(text)
    if not text:
        return []

    sentences: List[str] = []
    for para in re.split(r"\r?\n+", text):
        para = para.strip()
        if not para:
            continue
        parts = _SENT_SPLIT_RE.split(para)
        buf = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if buf:
                if _ABBREV_RE.search(buf):
                    buf = f"{buf} {part}"
                else:
                    sentences.append(buf)
                    buf = part
            else:
                buf = part
        if buf:
            sentences.append(buf)
    return sentences


def iob1_to_iob2(tags: Sequence[str]) -> List[str]:
    """
    IOB1: 'I-X' có thể mở đầu thực thể nếu trước đó không phải cùng loại.
    IOB2: thực thể luôn mở đầu bằng 'B-X'.
    Quy tắc: gặp I-X mà token trước đó không thuộc loại X (O hoặc loại khác) -> đổi thành B-X.
    Hàm là idempotent: chạy trên dữ liệu đã là IOB2 sẽ không đổi gì.
    """
    out: List[str] = []
    prev = "O"
    for t in tags:
        if t.startswith("I-") and (prev == "O" or prev[2:] != t[2:]):
            out.append("B-" + t[2:])
        else:
            out.append(t)
        prev = out[-1]
    return out


def read_conll(
    path: str | Path,
    token_col: int = 0,
    tag_col: int = -1,
    to_iob2: bool = True,
) -> List[Sentence]:
    """
    Đọc file định dạng CoNLL: mỗi dòng 'token ... tag', phân cách bằng tab/space.
    Dòng trống hoặc dòng bắt đầu bằng '-DOCSTART-' ngăn cách các câu.
    """
    sentences: List[Sentence] = []
    tokens: List[str] = []
    tags: List[str] = []

    def flush():
        nonlocal tokens, tags
        if tokens:
            processed_tags = iob1_to_iob2(tags) if to_iob2 else list(tags)
            sentences.append((tokens, processed_tags))
        tokens, tags = [], []

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("-DOCSTART-"):
                flush()
                continue
            cols = line.split()
            if len(cols) < 2:
                continue
            tokens.append(normalize_text(cols[token_col]))
            tags.append(cols[tag_col].strip())
    flush()
    return sentences


class Vocab:
    """Bảng ánh xạ chuỗi (word/char) sang ID nguyên và ngược lại."""

    def __init__(
        self,
        tokens: Sequence[str] | None = None,
        min_freq: int = 1,
        specials: Sequence[str] = (PAD, UNK),
    ):
        self.itos: List[str] = list(specials)
        self.stoi: Dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        self.freq: Counter[str] = Counter()

        if tokens is not None:
            self.freq.update(tokens)
            for tok, count in self.freq.most_common():
                if count >= min_freq and tok not in self.stoi:
                    self.stoi[tok] = len(self.itos)
                    self.itos.append(tok)

    def __len__(self) -> int:
        return len(self.itos)

    def get(self, tok: str, default: int | None = None) -> int:
        return self.stoi.get(tok, self.stoi[UNK] if default is None else default)

    @classmethod
    def from_itos(cls, itos: List[str], specials: Sequence[str] = (PAD, UNK)) -> Vocab:
        vocab = cls(tokens=None, specials=specials)
        vocab.itos = list(itos)
        vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
        return vocab

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK]


def build_vocabs(
    train: Sequence[Sentence],
    min_word_freq: int = 1,
    lower_words: bool = True,
) -> Tuple[Vocab, Vocab, Dict[str, int], Dict[int, str]]:
    """
    Xây dựng 3 từ điển chỉ từ tập train:
    - word_vocab: từ vựng từ
    - char_vocab: từ vựng ký tự (giữ nguyên hoa/thường)
    - tag_to_id, id_to_tag: từ điển nhãn, với 'O' luôn có id = 0
    """
    def wnorm(w: str) -> str:
        return w.lower() if lower_words else w

    word_vocab = Vocab([wnorm(w) for toks, _ in train for w in toks], min_freq=min_word_freq)
    char_vocab = Vocab([c for toks, _ in train for w in toks for c in w])

    tags = sorted({t for _, ts in train for t in ts}, key=lambda t: (t != "O", t))
    tag_to_id = {t: i for i, t in enumerate(tags)}  # 'O' luôn = 0
    id_to_tag = {i: t for t, i in tag_to_id.items()}
    return word_vocab, char_vocab, tag_to_id, id_to_tag


class NERDataset(Dataset):
    def __init__(
        self,
        sents: Sequence[Sentence],
        word_vocab: Vocab,
        char_vocab: Vocab,
        tag_to_id: Dict[str, int],
        lower_words: bool = True,
        max_word_len: int = 40,
        use_orth_feats: bool = False,
    ):
        self.sents = sents
        self.wv = word_vocab
        self.cv = char_vocab
        self.tag_to_id = tag_to_id
        self.lower = lower_words
        self.mwl = max_word_len
        self.use_orth_feats = use_orth_feats

    def __len__(self) -> int:
        return len(self.sents)

    def __getitem__(self, i: int):
        tokens, tags = self.sents[i]
        w_ids = [self.wv.get(t.lower() if self.lower else t) for t in tokens]
        c_ids = [[self.cv.get(c) for c in t[: self.mwl]] for t in tokens]
        t_ids = [self.tag_to_id.get(t, self.tag_to_id.get("O", 0)) for t in tags]
        if self.use_orth_feats:
            o_feats = [extract_orth_features(t) for t in tokens]
            return w_ids, c_ids, t_ids, o_feats
        return w_ids, c_ids, t_ids


def make_collate(pad_word: int = 0, pad_char: int = 0, pad_tag: int = 0):
    """Tạo collate_fn gom các mẫu có độ dài khác nhau thành batch tensor."""
    def collate(batch) -> Dict[str, torch.Tensor]:
        B = len(batch)
        has_orth = B > 0 and len(batch[0]) == 4
        lengths = torch.tensor([len(b[0]) for b in batch], dtype=torch.long)
        T = int(lengths.max()) if B > 0 else 0
        # Nếu câu rỗng hoặc không có từ nào, L ít nhất = 1
        all_word_chars = [w for b in batch for w in b[1]]
        L = max((len(w) for w in all_word_chars), default=1)
        L = max(L, 1)

        words = torch.full((B, T), pad_word, dtype=torch.long)
        chars = torch.full((B, T, L), pad_char, dtype=torch.long)
        tags = torch.full((B, T), pad_tag, dtype=torch.long)
        orth_feats = torch.zeros((B, T, ORTH_FEAT_DIM), dtype=torch.float32) if has_orth else None

        for i, item in enumerate(batch):
            w, c, t = item[0], item[1], item[2]
            n = len(w)
            if n > 0:
                words[i, :n] = torch.tensor(w, dtype=torch.long)
                tags[i, :n] = torch.tensor(t, dtype=torch.long)
                for j, cj in enumerate(c):
                    if len(cj) > 0:
                        chars[i, j, : len(cj)] = torch.tensor(cj, dtype=torch.long)
                if has_orth and orth_feats is not None:
                    orth_feats[i, :n] = torch.tensor(item[3], dtype=torch.float32)

        mask = torch.arange(T).unsqueeze(0) < lengths.unsqueeze(1) if T > 0 else torch.zeros((B, 0), dtype=torch.bool)
        out = {
            "words": words,
            "chars": chars,
            "tags": tags,
            "mask": mask,
            "lengths": lengths,
        }
        if orth_feats is not None:
            out["orth_feats"] = orth_feats
        return out

    return collate


def make_loader(
    ds: Dataset,
    batch_size: int = 32,
    shuffle: bool = False,
    pad_word: int = 0,
    pad_char: int = 0,
    pad_tag: int = 0,
) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=make_collate(pad_word=pad_word, pad_char=pad_char, pad_tag=pad_tag),
    )
