.\.venv_cuda\Scripts\python.exe -m pytest .\tests\test_crf.py -q# 🧭 Mentor Guide: Tiền xử lý dữ liệu → Word2Vec → BiLSTM-CRF cho NER tiếng Việt

> Dành cho **Thành viên 1** của đồ án NER (VNU-UET). File này được viết để bạn **vừa đọc vừa dùng coding agent** (Claude Code, Cursor, Copilot...) làm theo từng bước.
>
> **Cách học:** mỗi bước đều theo khuôn: **Mục tiêu → Tư duy (vì sao) → Cách làm → Code → Tự kiểm tra → Prompt cho coding agent**. Đừng nhảy cóc: mỗi bước có một bài test nhỏ, qua test mới sang bước tiếp theo.

---

## 0. Bản đồ tổng thể

```text
Dữ liệu thô (VLSP/PhoNER)
   │  B1-B2: đọc CoNLL, chuẩn hóa NFC, IOB1→IOB2, (tách từ nếu cần)
   ▼
Câu = list token + list nhãn BIO
   │  B3: xây Vocab (word / char / tag)
   │  B4: Word2Vec/FastText → ma trận embedding [V, 300]
   ▼
Tensor batch: word_ids [B,T], char_ids [B,T,L], tag_ids [B,T], mask [B,T]
   │  B5: Dataset + collate_fn (padding)
   ▼
┌──────────────── MÔ HÌNH ────────────────┐
│ word_emb(300) ─┐                         │
│                ├─ concat → Dropout       │
│ CharCNN(50) ───┘        │                │
│                    BiLSTM x2 (256/chiều) │   B6-B7
│                         │                │
│                  Linear → emissions[B,T,K]│
│                         │                │
│                       CRF (B8)           │
└──────────────────────────────────────────┘
   │  B9-B10: loss = NLL của CRF; huấn luyện; early stopping theo F1 dev
   ▼
B11: đánh giá seqeval (span-level, strict) → file dự đoán `Token \t True \t Pred`
```

**Ba câu hỏi cốt lõi bạn phải trả lời được sau khi học xong** (tự kiểm tra ở cuối file):
1. Vì sao cần CRF mà không chỉ softmax từng token?
2. Vì sao cần char embedding khi đã có word2vec?
3. Vì sao đánh giá bằng span-level F1 chứ không dùng token accuracy?

---

## 1. Chuẩn bị môi trường & cấu trúc thư mục

### Cài đặt
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch numpy gensim seqeval pyvi pyyaml tqdm
# (tùy chọn) pip install wandb
```

### Cấu trúc (khớp với tài liệu đặc tả của nhóm)
```text
VietnameseNER/
├── data/raw/  data/processed/{syllable,word}/
├── configs/bilstm_crf.yaml
├── src/
│   ├── data_loader/
│   │   ├── conll_dataset.py     # đọc CoNLL, chuẩn hóa, vocab, Dataset, collate
│   │   └── embeddings.py        # word2vec/fastText → embedding matrix
│   ├── models/bilstm_crf/
│   │   ├── char_encoder.py
│   │   ├── crf.py
│   │   └── model.py
│   └── evaluation/metrics.py    # (TV2 viết; bạn dùng chung)
├── scripts/train_bilstm.py
└── tests/test_crf.py  tests/test_data.py
```

> 💡 **Lưu ý:** nếu repo của bạn đang có một file `bilstm_crf.py` đơn lẻ (chỉ dùng word ID), hãy giữ lại làm baseline "word-only", rồi tách dần code theo cấu trúc trên. Đây cũng chính là **ablation** đầu tiên của bạn: word-only vs word+char.

**🤖 Prompt cho coding agent:**
> "Tạo cấu trúc thư mục như sau cho project NER (liệt kê cây thư mục), thêm file `__init__.py` rỗng cho mỗi package, tạo `requirements.txt` với torch, numpy, gensim, seqeval, pyvi, pyyaml, tqdm. Chưa viết logic."

---

## BƯỚC 1 — Hiểu dữ liệu: CoNLL và nhãn BIO

### Mục tiêu
Biết chính xác file dữ liệu trông như thế nào và nhãn BIO nghĩa là gì **trước khi viết code**.

### Tư duy
NER là **gán nhãn chuỗi**: mỗi token một nhãn.

```text
Nguyễn_Văn_A    B-PER      ← B = Begin: token đầu của thực thể PER
làm_việc        O          ← O = Outside: không thuộc thực thể nào
tại             O
Đại_học         B-ORG
Quốc_gia        I-ORG      ← I = Inside: token tiếp theo của CÙNG thực thể
Hà_Nội          I-ORG
                           ← dòng trống = hết câu
```

**Quy tắc BIO hợp lệ:** `I-X` chỉ được đứng sau `B-X` hoặc `I-X`. Ví dụ `O → I-PER` là **không hợp lệ**. (Điều này liên quan trực tiếp đến vì sao ta cần CRF ở Bước 8.)

### Hai điểm "bẫy" của dữ liệu thật
| Bẫy | Chi tiết | Cách xử lý |
|---|---|---|
| **VLSP có nhiều cột** | VLSP 2016 thường có 4 cột `word POS chunk NER`; có bản dùng định dạng **IOB1** (chỉ dùng `B-` khi hai thực thể cùng loại đứng liền nhau, còn lại dùng `I-`) | Kiểm tra bằng mắt vài dòng; viết hàm chuyển **IOB1 → IOB2** (Bước 2) |
| **PhoNER_COVID19 có tập nhãn khác** | Không phải PER/LOC/ORG/MISC mà là nhãn miền y tế (ví dụ `PATIENT_ID`, `NAME`, `AGE`, `LOCATION`, `ORGANIZATION`, `DATE`, `SYMPTOM_AND_DISEASE`...) | **Đừng hard-code 4 nhãn**; luôn xây tag vocab từ dữ liệu |

> ⚠️ Hãy mở file thật ra và xác nhận định dạng thay vì tin vào ghi nhớ của mình (hoặc của tôi). Nguồn dữ liệu có thể khác phiên bản.

### Tự kiểm tra
Viết script đếm: số câu, số token, phân bố nhãn, độ dài câu trung bình/lớn nhất, số câu dài > 100 token.

**🤖 Prompt:**
> "Đây là file `data/raw/<tên_file>` . Hãy xem 30 dòng đầu, cho tôi biết: số cột, định dạng nhãn (IOB1 hay IOB2), có dòng `-DOCSTART-` không. Sau đó viết `notebooks/eda.py` thống kê số câu, số token, phân bố nhãn, độ dài câu (mean, p95, max). Giải thích từng kết quả."

---

## BƯỚC 2 — Đọc dữ liệu, chuẩn hóa NFC, chuyển IOB2

### Mục tiêu
Một hàm `read_conll(path)` trả về `List[Tuple[List[str], List[str]]]` = danh sách `(tokens, tags)` **sạch và nhất quán**.

### Tư duy: vì sao phải chuẩn hóa Unicode NFC?
Tiếng Việt có dấu có thể được mã hóa theo **2 cách** cho cùng một chữ nhìn y hệt:
- NFC (dựng sẵn): `ệ` = 1 code point
- NFD (tổ hợp): `e` + dấu mũ + dấu nặng = 3 code point

Nếu dữ liệu train dùng NFC còn lúc suy luận người dùng nhập NFD, mô hình sẽ thấy **từ khác, ký tự khác** → tra vocab thất bại, char embedding sai. Vì vậy: **chuẩn hóa NFC ở mọi nơi** (train, dev, test, lúc demo).

### Code: `src/data_loader/conll_dataset.py` (phần 1)

```python
from __future__ import annotations
import unicodedata
from pathlib import Path
from typing import List, Tuple

Sentence = Tuple[List[str], List[str]]  # (tokens, tags)


def normalize_text(s: str) -> str:
    """Chuẩn hóa Unicode NFC + bỏ khoảng trắng thừa."""
    return unicodedata.normalize("NFC", s).strip()


def iob1_to_iob2(tags: List[str]) -> List[str]:
    """
    IOB1: 'I-X' có thể mở đầu thực thể.  IOB2: thực thể luôn mở đầu bằng 'B-X'.
    Quy tắc: gặp I-X mà token trước đó không thuộc loại X (O hoặc loại khác) -> đổi thành B-X.
    Chạy được cả trên dữ liệu đã là IOB2 (không đổi gì).
    """
    out, prev = [], "O"
    for t in tags:
        if t.startswith("I-") and (prev == "O" or prev[2:] != t[2:]):
            out.append("B-" + t[2:])
        else:
            out.append(t)
        prev = out[-1]
    return out


def read_conll(path: str | Path, token_col: int = 0, tag_col: int = -1,
               to_iob2: bool = True) -> List[Sentence]:
    """
    Đọc file CoNLL: mỗi dòng 'token ... tag', dòng trống ngăn cách câu.
    token_col/tag_col: chỉ số cột (VLSP 4 cột -> tag_col=-1 hoặc 3).
    Tách cột bằng whitespace/tab.
    """
    sentences: List[Sentence] = []
    tokens: List[str] = []
    tags: List[str] = []

    def flush():
        nonlocal tokens, tags
        if tokens:
            t = iob1_to_iob2(tags) if to_iob2 else tags
            sentences.append((tokens, t))
        tokens, tags = [], []

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("-DOCSTART-"):
                flush()
                continue
            cols = line.split()
            if len(cols) < 2:           # dòng lỗi: bỏ qua nhưng nên log
                continue
            tokens.append(normalize_text(cols[token_col]))
            tags.append(cols[tag_col].strip())
    flush()
    return sentences
```

### Về tách từ (word-level vs syllable-level)
- **Syllable-level:** mỗi token = 1 âm tiết (`Hà`, `Nội`). Đây là dạng "thô".
- **Word-level:** ghép âm tiết thành từ bằng `_` (`Hà_Nội`). Dùng `pyvi` hoặc VnCoreNLP.
- Với **BiLSTM + word2vec**, nên dùng **word-level** để khớp với embedding tiền huấn luyện đã tách từ (xem Bước 4).

> ⚠️ **Bẫy lớn nhất:** nếu bạn tự tách từ lại từ văn bản thô, **ranh giới nhãn có thể lệch** (một nhãn gắn trên âm tiết nhưng từ tách gộp 2 âm tiết thuộc 2 thực thể khác nhau). Cách an toàn: dùng bản **word-level có sẵn** của dataset nếu có (PhoNER_COVID19 có cả hai bản); nếu tự tách thì phải **căn lại nhãn** và đếm số trường hợp xung đột.

### Tự kiểm tra (`tests/test_data.py`)
```python
from src.data_loader.conll_dataset import iob1_to_iob2, normalize_text

def test_iob1_to_iob2():
    assert iob1_to_iob2(["I-PER", "I-PER", "O", "I-LOC"]) == ["B-PER", "I-PER", "O", "B-LOC"]
    assert iob1_to_iob2(["B-PER", "I-PER"]) == ["B-PER", "I-PER"]          # idempotent
    assert iob1_to_iob2(["I-PER", "I-ORG"]) == ["B-PER", "B-ORG"]          # đổi loại -> B mới

def test_nfc():
    nfd = "Vie\u0323\u0302t"  # 'Việt' dạng tổ hợp
    assert normalize_text(nfd) == "Việt"
```

**🤖 Prompt:**
> "Viết `src/data_loader/conll_dataset.py` gồm `normalize_text`, `iob1_to_iob2`, `read_conll` theo mô tả. Viết `tests/test_data.py` với pytest. Chạy test và sửa đến khi pass. Sau đó chạy `read_conll` trên train/dev/test của VLSP, in 3 câu đầu và xác nhận tất cả nhãn đều hợp lệ BIO (không có `I-X` đứng sau `O`)."

---

## BƯỚC 3 — Xây Vocabulary (word / char / tag)

### Mục tiêu
Ánh xạ chuỗi → số nguyên. Có 3 từ điển: **word**, **char**, **tag**.

### Tư duy
Mạng nơ-ron chỉ nhận số. Mỗi từ → một ID → tra bảng embedding để lấy vector.

Hai token đặc biệt:
- `<PAD>` = 0: đệm để các câu trong batch bằng độ dài. **Sẽ bị mask**, không được ảnh hưởng loss.
- `<UNK>` = 1: từ lạ (không có trong vocab). Lúc test sẽ gặp rất nhiều từ lạ → cần xử lý tốt.

**Quy tắc vàng chống rò rỉ dữ liệu (data leakage):** vocab chỉ xây từ **tập train** (hoặc embedding ngoài). **Không** dùng dev/test để xây vocab. Từ nào ở dev/test mà không có trong vocab → `<UNK>` (và đây chính là chỗ char embedding phát huy tác dụng).

**Tag vocab không có PAD**: để `"O"` = 0 cho tiện. Vị trí pad sẽ có nhãn 0 nhưng **mask** sẽ loại bỏ.

### Code (phần 2 của `conll_dataset.py`)
```python
from collections import Counter

PAD, UNK = "<PAD>", "<UNK>"


class Vocab:
    def __init__(self, tokens: List[str] | None = None, min_freq: int = 1, specials=(PAD, UNK)):
        self.itos: List[str] = list(specials)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.freq = Counter()
        if tokens is not None:
            self.freq.update(tokens)
            for tok, c in self.freq.most_common():
                if c >= min_freq and tok not in self.stoi:
                    self.stoi[tok] = len(self.itos)
                    self.itos.append(tok)

    def __len__(self): return len(self.itos)
    def get(self, tok: str, default: int | None = None) -> int:
        return self.stoi.get(tok, self.stoi[UNK] if default is None else default)

    @property
    def pad_id(self): return self.stoi[PAD]
    @property
    def unk_id(self): return self.stoi[UNK]


def build_vocabs(train: List[Sentence], min_word_freq: int = 1, lower_words: bool = True):
    def wnorm(w): return w.lower() if lower_words else w

    word_vocab = Vocab([wnorm(w) for toks, _ in train for w in toks], min_freq=min_word_freq)
    char_vocab = Vocab([c for toks, _ in train for w in toks for c in w])

    tags = sorted({t for _, ts in train for t in ts}, key=lambda t: (t != "O", t))
    tag_to_id = {t: i for i, t in enumerate(tags)}   # "O" luôn = 0
    id_to_tag = {i: t for t, i in tag_to_id.items()}
    return word_vocab, char_vocab, tag_to_id, id_to_tag
```

### Vì sao lowercase từ?
Word embedding thường được huấn luyện trên văn bản đã lowercase (kiểm tra với embedding bạn dùng!). Mất thông tin viết hoa ở nhánh word, **nhưng** nhánh char giữ nguyên chữ hoa (ta xây char vocab trên chữ gốc) → bù lại được. Đây là một lý do đẹp để dùng cả hai nhánh.

### Tự kiểm tra
- `len(word_vocab)`, `len(char_vocab)`, `tag_to_id` in ra có hợp lý? Tag `O` có id 0?
- Tỉ lệ token ở **dev** bị `<UNK>` là bao nhiêu %? (Ghi lại con số này — nó sẽ giải thích vì sao char-CNN giúp ích.)

**🤖 Prompt:**
> "Thêm `Vocab` và `build_vocabs` vào conll_dataset.py. Viết test: PAD=0, UNK=1, tag 'O' có id 0, vocab chỉ xây từ train. In OOV rate của dev và test theo word (sau lowercase)."

---

## BƯỚC 4 — Word2Vec / FastText: từ vector tiền huấn luyện

### Mục tiêu
Tạo ma trận `emb_matrix` kích thước `[len(word_vocab), 300]` để khởi tạo lớp `nn.Embedding`.

### Tư duy: embedding là gì và vì sao nên dùng pretrained?
- **Embedding** = mỗi từ là một vector dày (300 chiều). Các từ có cách dùng tương tự (`Hà_Nội`, `Huế`) có vector gần nhau.
- Dữ liệu NER gán nhãn rất **nhỏ** (vài chục nghìn câu). Một bảng embedding khởi tạo ngẫu nhiên học từ đó sẽ nghèo nàn. Vector pretrained học từ hàng tỉ từ **không cần nhãn** → mang tri thức ngữ nghĩa sẵn → thường là lợi thế rõ rệt cho từ hiếm.
- **Word2Vec (Skip-gram):** dự đoán từ ngữ cảnh quanh một từ. **FastText:** như Word2Vec nhưng cộng thêm vector của các n-gram ký tự → xử lý từ lạ tốt hơn (mà không cần nhánh char riêng... dù ta vẫn dùng cả hai).

### Ba lựa chọn (xếp theo độ khuyến nghị)
| Lựa chọn | Khi nào | Ghi chú |
|---|---|---|
| **A. Dùng pretrained có sẵn** (khuyên dùng) | Luôn nên thử đầu tiên | Ví dụ PhoW2V (VinAI) hoặc FastText `cc.vi.300`. **Phải kiểm tra:** embedding đó huấn luyện trên *âm tiết* hay *từ ghép (có `_`)*, có lowercase không → phải khớp với cách bạn tokenize |
| **B. Tự huấn luyện Word2Vec bằng gensim** | Không có pretrained phù hợp, hoặc muốn tự học để báo cáo | Cần **corpus lớn không nhãn** (báo, wiki). Chỉ huấn luyện trên tập train NER sẽ rất yếu |
| **C. Khởi tạo ngẫu nhiên** | Làm baseline/ablation | Dùng để chứng minh "pretrained embedding giúp bao nhiêu F1" |

> ⚠️ Tải file embedding từ nguồn chính thức, kiểm tra tên file/URL hiện tại (có thể đã đổi). Tránh dùng corpus có chứa câu của tập test.

### Code: `src/data_loader/embeddings.py`
```python
from __future__ import annotations
import numpy as np
from gensim.models import KeyedVectors, Word2Vec
from .conll_dataset import Vocab


def load_pretrained(path: str, binary: bool = False) -> KeyedVectors:
    """Đọc file .txt/.vec (binary=False) hoặc .bin (binary=True) dạng word2vec."""
    return KeyedVectors.load_word2vec_format(path, binary=binary)


def train_word2vec(sentences: list[list[str]], dim: int = 300, window: int = 5,
                   min_count: int = 2, epochs: int = 10, sg: int = 1, workers: int = 4) -> KeyedVectors:
    """Tự huấn luyện (sg=1: skip-gram). sentences là list các câu đã tách token (lowercase)."""
    model = Word2Vec(sentences=sentences, vector_size=dim, window=window,
                     min_count=min_count, sg=sg, epochs=epochs, workers=workers)
    return model.wv


def build_embedding_matrix(vocab: Vocab, kv: KeyedVectors | None, dim: int = 300, seed: int = 42):
    """
    Trả về (matrix [V, dim], thống kê coverage).
    - PAD: vector 0.
    - Từ có trong kv: dùng vector pretrained (thử nguyên dạng, rồi lowercase).
    - Từ không có: khởi tạo ngẫu nhiên nhỏ (để mô hình còn tinh chỉnh được).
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
    stats = {"vocab": len(vocab), "found": hit, "coverage": hit / max(1, len(vocab) - 2)}
    return mat, stats
```

### Tự kiểm tra
- In `coverage`. Nếu **< 60–70%** gần như chắc chắn bạn **lệch tokenization** (embedding dùng `Hà_Nội` còn dữ liệu của bạn là `Hà`,`Nội`; hoặc khác lowercase). Đừng đi tiếp khi chưa hiểu vì sao.
- `kv.most_similar("hà_nội")` có ra các địa danh không? (Sanity check chất lượng.)

### Chọn: freeze hay fine-tune embedding?
- **Fine-tune** (mặc định): cho phép vector điều chỉnh theo NER; nhưng từ hiếm có thể bị "lệch".
- **Freeze:** giữ nguyên tri thức pretrained; ít tham số hơn.
Hãy coi đây là **một ablation** trong báo cáo.

**🤖 Prompt:**
> "Viết `embeddings.py` theo mô tả. Với file embedding `<đường dẫn>` hãy kiểm tra: có header không, từ ghép dùng `_` hay khoảng trắng, có lowercase không. Tính coverage của vocab train và in 20 từ không có trong embedding. Đề xuất cách chỉnh tokenization để tăng coverage (nhưng đừng sửa dữ liệu test)."

---

## BƯỚC 5 — Dataset, collate_fn, padding, mask

### Mục tiêu
Biến list câu thành batch tensor:
- `word_ids [B,T]`, `char_ids [B,T,L]`, `tag_ids [B,T]`, `mask [B,T]` (bool), `lengths [B]`.

### Tư duy
- Mỗi câu một độ dài khác nhau → **pad** về độ dài câu dài nhất trong batch (không phải toàn tập — tiết kiệm bộ nhớ).
- `mask[b,t] = True` nếu vị trí `t` là token thật. Mask dùng ở 3 nơi: BiLSTM (pack), CRF (loss & decode), và khi tính metric.
- Char: mỗi từ là chuỗi ký tự; pad theo **từ dài nhất trong batch**, và **cắt** ở `max_word_len` (ví dụ 40) để tránh một từ dị thường làm phình tensor.

### Code (phần 3 của `conll_dataset.py`)
```python
import torch
from torch.utils.data import Dataset, DataLoader


class NERDataset(Dataset):
    def __init__(self, sents: List[Sentence], word_vocab: Vocab, char_vocab: Vocab,
                 tag_to_id: dict, lower_words: bool = True, max_word_len: int = 40):
        self.sents, self.wv, self.cv = sents, word_vocab, char_vocab
        self.tag_to_id, self.lower, self.mwl = tag_to_id, lower_words, max_word_len

    def __len__(self): return len(self.sents)

    def __getitem__(self, i):
        tokens, tags = self.sents[i]
        w_ids = [self.wv.get(t.lower() if self.lower else t) for t in tokens]
        c_ids = [[self.cv.get(c) for c in t[: self.mwl]] for t in tokens]
        t_ids = [self.tag_to_id[t] for t in tags]
        return w_ids, c_ids, t_ids


def make_collate(pad_word: int = 0, pad_char: int = 0, pad_tag: int = 0):
    def collate(batch):
        B = len(batch)
        lengths = torch.tensor([len(b[0]) for b in batch])
        T = int(lengths.max())
        L = max(len(w) for b in batch for w in b[1])

        words = torch.full((B, T), pad_word, dtype=torch.long)
        chars = torch.full((B, T, L), pad_char, dtype=torch.long)
        tags = torch.full((B, T), pad_tag, dtype=torch.long)
        for i, (w, c, t) in enumerate(batch):
            n = len(w)
            words[i, :n] = torch.tensor(w)
            tags[i, :n] = torch.tensor(t)
            for j, cj in enumerate(c):
                chars[i, j, : len(cj)] = torch.tensor(cj)
        mask = torch.arange(T).unsqueeze(0) < lengths.unsqueeze(1)   # [B,T] bool
        return {"words": words, "chars": chars, "tags": tags, "mask": mask, "lengths": lengths}
    return collate


def make_loader(ds, batch_size=32, shuffle=False):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=make_collate())
```

### Tự kiểm tra
```python
batch = next(iter(make_loader(train_ds, 4)))
for k, v in batch.items(): print(k, v.shape, v.dtype)
assert (batch["mask"].sum(1) == batch["lengths"]).all()
# Với 1 câu, giải mã ngược words/tags -> in ra, so với file gốc bằng mắt
```

**🤖 Prompt:**
> "Thêm `NERDataset`, `make_collate`, `make_loader`. Viết test: shape của batch, mask khớp lengths, vị trí pad của words/chars đều = 0, decode ngược một câu từ ID về chữ và so sánh với câu gốc."

---

## BƯỚC 6 — Character encoder (Char-CNN)

### Mục tiêu
Với mỗi từ, tạo vector đặc trưng hình thái **độ dài cố định** (ví dụ 50 chiều) từ chuỗi ký tự của nó.

### Tư duy: vì sao cần?
- Từ lạ (`<UNK>`) mất hết thông tin ở nhánh word. Nhưng `Nguyễn_Thị_Hồng` dù lạ, các ký tự (chữ hoa đầu, dấu tiếng Việt, chữ số, ký tự đặc biệt) vẫn "kể" được nhiều điều: có vẻ là tên người, có vẻ là ngày tháng, có vẻ là mã số...
- **Char-CNN:** coi từ như "ảnh 1 chiều" các ký tự → bộ lọc tích chập quét theo cửa sổ 3 ký tự (như tri-gram ký tự) → **max-pooling** lấy phản hồi mạnh nhất của mỗi bộ lọc → vector độ dài cố định, **bất kể từ dài ngắn**.

```text
"Hà_Nội"  →  [H,à,_,N,ộ,i]  →  Embedding(30)  →  Conv1d(k=3, 50 filter)  →  ReLU
          →  max theo chiều ký tự  →  vector 50 chiều
```

### Code: `src/models/bilstm_crf/char_encoder.py`
```python
import torch
import torch.nn as nn


class CharCNN(nn.Module):
    def __init__(self, n_chars: int, char_dim: int = 30, num_filters: int = 50,
                 kernel_size: int = 3, dropout: float = 0.5, pad_idx: int = 0):
        super().__init__()
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=pad_idx)
        self.conv = nn.Conv1d(char_dim, num_filters, kernel_size, padding=kernel_size // 2)
        self.drop = nn.Dropout(dropout)
        self.out_dim = num_filters

    def forward(self, chars: torch.Tensor) -> torch.Tensor:
        # chars: [B, T, L]  ->  [B, T, num_filters]
        B, T, L = chars.shape
        x = self.emb(chars.view(B * T, L))      # [BT, L, D]
        x = self.drop(x).transpose(1, 2)        # [BT, D, L]  (Conv1d cần kênh ở chiều 1)
        x = torch.relu(self.conv(x))            # [BT, F, L]
        x = x.max(dim=2).values                 # max-pool theo chiều ký tự -> [BT, F]
        return x.view(B, T, -1)
```

> **Chi tiết cần hiểu:** vị trí pad ký tự có embedding = 0 nhưng sau conv vẫn có `bias`, nên max-pool đôi khi chọn nhầm pad. Ảnh hưởng thường nhỏ; nếu muốn chặt chẽ, nhân mask ký tự (đặt −inf ở vị trí pad trước khi max). Có thể làm đó như bài tập nâng cao.

### Biến thể: Char-BiLSTM (để so sánh trong báo cáo)
Chạy LSTM 2 chiều trên chuỗi ký tự, nối trạng thái ẩn cuối của hai hướng. Dùng `pack_padded_sequence` theo độ dài từ. Chậm hơn nhưng giữ thông tin thứ tự/đầu-cuối từ tốt hơn. Hãy xem nó như **một ablation: Char-CNN vs Char-LSTM**.

### Tự kiểm tra
```python
enc = CharCNN(n_chars=len(char_vocab))
out = enc(batch["chars"]); assert out.shape == (B, T, 50)
```

**🤖 Prompt:**
> "Viết `char_encoder.py` với `CharCNN`. Viết thêm `CharBiLSTM` cùng interface (input [B,T,L], output [B,T,D]) dùng pack_padded_sequence theo độ dài từng từ (lưu ý từ độ dài 0 → clamp lên 1). Test shape cho cả hai."

---

## BƯỚC 7 — BiLSTM: mã hóa ngữ cảnh

### Mục tiêu
Từ chuỗi `x_t = [word_emb ; char_vec]` tạo ra `h_t` chứa thông tin **cả hai phía** của câu.

### Tư duy
- **LSTM** đọc tuần tự, có "cổng" quyết định nhớ/quên → xử lý được phụ thuộc xa.
- **Bi**LSTM: một LSTM đọc xuôi, một đọc ngược, nối kết quả: `h_t = [→h_t ; ←h_t]` (512 chiều nếu hidden=256).
- Vì sao hai chiều? Để gán nhãn cho `Hà_Nội` trong *"đại học Hà_Nội"* hay *"sống ở Hà_Nội"*, ta cần nhìn **cả từ phía trước lẫn phía sau**.
- Sau BiLSTM là `Linear(512 → K)` tạo **emission scores** `p[t, k]`: "điểm" token `t` mang nhãn `k` nếu chỉ nhìn ngữ cảnh (chưa xét nhãn các từ kề).

### Hai điểm kỹ thuật quan trọng
1. **Packing:** để LSTM không "đọc" token pad, dùng `pack_padded_sequence(..., enforce_sorted=False)`; `lengths` phải nằm trên **CPU**.
2. **Dropout:** (a) sau concat embedding, (b) sau BiLSTM, (c) giữa các tầng LSTM (tham số `dropout` của `nn.LSTM`, chỉ có tác dụng khi `num_layers>1`).

(Code BiLSTM nằm trong mô hình ở Bước 9.)

---

## BƯỚC 8 — CRF: trái tim của mô hình (tự cài đặt)

### Mục tiêu
Lớp `CRF` có 2 chức năng: **loss** (negative log-likelihood) và **decode** (Viterbi).

### Tư duy: vì sao softmax từng token chưa đủ?
Softmax quyết định từng token **độc lập** → có thể ra `O, I-PER, I-LOC` (chuỗi phi lý). CRF học thêm **ma trận chuyển tiếp** `A[i,j]` = điểm đi từ nhãn `i` sang nhãn `j`; sau khi học, `A[O → I-PER]` sẽ rất âm, `A[B-PER → I-PER]` dương. Nhờ đó mô hình chọn **cả chuỗi nhãn tốt nhất**.

### Toán học (đọc chậm)
Điểm của một chuỗi nhãn `y` cho câu `X`:

```text
s(X, y) = start[y_1] + Σ_t emission[t, y_t] + Σ_t A[y_(t-1), y_t] + end[y_N]
```

Xác suất chuỗi: `P(y|X) = exp(s(X,y)) / Z(X)`, trong đó
`Z(X) = Σ_{mọi y'} exp(s(X,y'))` — tổng trên **K^N** chuỗi (cực lớn!).

**Loss** = `−log P(y*|X) = log Z(X) − s(X, y*)`

Mấu chốt là tính `log Z` **không liệt kê hết** bằng **thuật toán forward (quy hoạch động)**:

```text
α_1(k) = start[k] + emission[1, k]
α_t(k) = emission[t, k] + logsumexp_j ( α_(t-1)(j) + A[j, k] )
log Z  = logsumexp_k ( α_N(k) + end[k] )
```

Dùng `logsumexp` (log-space) để tránh tràn/underflow số.

**Viterbi** (giải mã): thay `logsumexp` bằng `max` và lưu con trỏ `backpointer` để lần ngược ra chuỗi tốt nhất.

### Code: `src/models/bilstm_crf/crf.py`
```python
import torch
import torch.nn as nn


class CRF(nn.Module):
    """
    Linear-chain CRF, batch_first.
    emissions: [B, T, K] float;  tags: [B, T] long;  mask: [B, T] bool
    Yêu cầu: mask[:, 0] == True (mọi câu có ít nhất 1 token) và mask liền mạch (True... rồi False...).
    transitions[i, j] = điểm chuyển từ nhãn i sang nhãn j.
    """

    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        for p in (self.start_transitions, self.end_transitions, self.transitions):
            nn.init.uniform_(p, -0.1, 0.1)

    # ---- điểm của chuỗi nhãn đúng ----
    def _score(self, emissions, tags, mask):
        B, T, _ = emissions.shape
        mf = mask.float()
        score = self.start_transitions[tags[:, 0]]
        score = score + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, T):
            trans = self.transitions[tags[:, t - 1], tags[:, t]]
            emit = emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score = score + (trans + emit) * mf[:, t]
        last_idx = mask.long().sum(1) - 1                       # vị trí token cuối thật
        last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        return score + self.end_transitions[last_tags]

    # ---- log Z bằng thuật toán forward ----
    def _log_partition(self, emissions, mask):
        B, T, K = emissions.shape
        alpha = self.start_transitions.unsqueeze(0) + emissions[:, 0]        # [B,K]
        for t in range(1, T):
            # [B,K,1] + [1,K,K] + [B,1,K] -> [B,K,K]; logsumexp theo chiều "từ" (dim=1)
            nxt = torch.logsumexp(
                alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, t].unsqueeze(1),
                dim=1)
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)         # bước pad: giữ nguyên
        return torch.logsumexp(alpha + self.end_transitions.unsqueeze(0), dim=1)

    def forward(self, emissions, tags, mask, reduction: str = "mean"):
        """Trả về NLL (>= 0). Dùng làm loss."""
        nll = self._log_partition(emissions, mask) - self._score(emissions, tags, mask)
        if reduction == "mean":
            return nll.mean()
        if reduction == "sum":
            return nll.sum()
        return nll

    @torch.no_grad()
    def decode(self, emissions, mask):
        """Viterbi. Trả về List[List[int]] (độ dài từng câu = số token thật)."""
        B, T, K = emissions.shape
        score = self.start_transitions.unsqueeze(0) + emissions[:, 0]        # [B,K]
        history = []
        for t in range(1, T):
            cand = score.unsqueeze(2) + self.transitions.unsqueeze(0)        # [B,K(from),K(to)]
            best, best_prev = cand.max(dim=1)                                # [B,K]
            nxt = best + emissions[:, t]
            score = torch.where(mask[:, t].unsqueeze(1), nxt, score)
            history.append(best_prev)                                        # history[t-1]: con trỏ cho bước t
        score = score + self.end_transitions.unsqueeze(0)
        best_last = score.argmax(1)
        lengths = mask.long().sum(1)
        paths = []
        for b in range(B):
            tag = int(best_last[b])
            path = [tag]
            for t in range(int(lengths[b]) - 1, 0, -1):
                tag = int(history[t - 1][b, tag])
                path.append(tag)
            paths.append(path[::-1])
        return paths
```

### ✅ Bài test BẮT BUỘC: so với vét cạn (brute force)
Đây là cách xác nhận CRF của bạn **đúng** mà không cần tin ai cả.

```python
# tests/test_crf.py
import itertools, torch
from src.models.bilstm_crf.crf import CRF

def brute_force(crf, em, mask_len):
    """em: [T,K] của 1 câu. Trả về (logZ, best_path, best_score) bằng cách liệt kê hết K^T chuỗi."""
    T, K = mask_len, em.shape[1]
    scores, paths = [], []
    for y in itertools.product(range(K), repeat=T):
        s = crf.start_transitions[y[0]] + em[0, y[0]]
        for t in range(1, T):
            s = s + crf.transitions[y[t-1], y[t]] + em[t, y[t]]
        s = s + crf.end_transitions[y[-1]]
        scores.append(s); paths.append(list(y))
    scores = torch.stack(scores)
    return torch.logsumexp(scores, 0), paths[int(scores.argmax())]

def test_crf_matches_bruteforce():
    torch.manual_seed(0)
    K, T = 4, 5
    crf = CRF(K)
    em = torch.randn(2, T, K)
    mask = torch.tensor([[1,1,1,1,1],[1,1,1,0,0]], dtype=torch.bool)   # câu 2 dài 3 (có pad)
    tags = torch.randint(0, K, (2, T))

    logz = crf._log_partition(em, mask)
    for b, n in enumerate([5, 3]):
        ref_logz, ref_path = brute_force(crf, em[b], n)
        assert torch.allclose(logz[b], ref_logz, atol=1e-4)
        assert crf.decode(em, mask)[b] == ref_path

    nll = crf(em, tags, mask, reduction="none")
    assert (nll >= -1e-5).all()          # NLL luôn >= 0
```
Nếu test pass → forward + Viterbi + masking của bạn đúng.

### Ràng buộc BIO (nâng cao, tùy chọn)
Có thể khóa các chuyển tiếp **phi lý** (ví dụ `O → I-X`, `B-X → I-Y`) bằng cách đặt `transitions[i,j] = -1e4` (không học) hoặc thêm mặt nạ cố định. Có thể báo cáo thành một ablation: *CRF tự học* vs *CRF + ràng buộc BIO*.

**🤖 Prompt:**
> "Viết `crf.py` và `tests/test_crf.py` như trên. Chạy test. Nếu fail, hãy debug bằng cách in alpha ở từng bước và so với brute-force; giải thích cho tôi lỗi nằm ở đâu và vì sao. Sau đó viết thêm test: sau khi huấn luyện 200 bước trên 1 batch nhỏ, loss phải giảm mạnh."

---

## BƯỚC 9 — Ghép thành mô hình hoàn chỉnh

### Mục tiêu
`BiLSTMCRF` nhận batch và trả về **loss** (khi train) hoặc **dự đoán** (khi suy luận).

### Luồng tensor (ghi nhớ shape!)
```text
words [B,T]  → Embedding(V,300)   → [B,T,300]
chars [B,T,L]→ CharCNN            → [B,T,50]
concat       →                      [B,T,350] → Dropout
pack → BiLSTM(256, 2 tầng, bi) → unpack → [B,T,512] → Dropout
Linear(512→K) →  emissions [B,T,K]
CRF.forward(emissions, tags, mask) → loss
CRF.decode(emissions, mask)        → List[List[int]]
```

### Kỹ thuật: Word dropout (thay từ bằng UNK ngẫu nhiên)
Khi train, thay ngẫu nhiên ~5% từ bằng `<UNK>`. Mục đích: ép mô hình **học dùng nhánh char và ngữ cảnh** thay vì dựa dẫm vào định danh từ; giảm khoảng cách giữa train (ít UNK) và test (nhiều UNK).

### Code: `src/models/bilstm_crf/model.py`
```python
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from .char_encoder import CharCNN
from .crf import CRF


class BiLSTMCRF(nn.Module):
    def __init__(self, vocab_size: int, num_tags: int, n_chars: int = 0,
                 word_dim: int = 300, emb_matrix: np.ndarray | None = None, freeze_emb: bool = False,
                 char_dim: int = 30, char_filters: int = 50, use_char: bool = True,
                 hidden: int = 256, num_layers: int = 2, dropout: float = 0.33,
                 word_dropout: float = 0.05, pad_idx: int = 0, unk_idx: int = 1):
        super().__init__()
        self.pad_idx, self.unk_idx, self.word_dropout = pad_idx, unk_idx, word_dropout
        self.use_char = use_char and n_chars > 0

        self.word_emb = nn.Embedding(vocab_size, word_dim, padding_idx=pad_idx)
        if emb_matrix is not None:
            self.word_emb.weight.data.copy_(torch.from_numpy(emb_matrix))
        self.word_emb.weight.requires_grad = not freeze_emb

        in_dim = word_dim
        if self.use_char:
            self.char_enc = CharCNN(n_chars, char_dim, char_filters, pad_idx=pad_idx)
            in_dim += self.char_enc.out_dim

        self.drop_in = nn.Dropout(dropout)
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=num_layers, bidirectional=True,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.drop_out = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_tags)
        self.crf = CRF(num_tags)

    def _emissions(self, words, chars, lengths):
        if self.training and self.word_dropout > 0:
            drop = (torch.rand_like(words, dtype=torch.float) < self.word_dropout) & (words != self.pad_idx)
            words = words.masked_fill(drop, self.unk_idx)

        x = self.word_emb(words)
        if self.use_char:
            x = torch.cat([x, self.char_enc(chars)], dim=-1)
        x = self.drop_in(x)

        T = x.size(1)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        return self.fc(self.drop_out(out))                       # [B,T,K]

    def loss(self, batch):
        em = self._emissions(batch["words"], batch["chars"], batch["lengths"])
        return self.crf(em, batch["tags"], batch["mask"], reduction="mean")

    @torch.no_grad()
    def predict(self, batch):
        self.eval()
        em = self._emissions(batch["words"], batch["chars"], batch["lengths"])
        return self.crf.decode(em, batch["mask"])
```

### Tự kiểm tra: "overfit 1 batch"
Cách debug số 1 của deep learning: lấy **1 batch nhỏ**, train 200–300 bước. Loss phải về gần 0 và dự đoán khớp nhãn đúng. Nếu không → có bug (mask, shape, learning rate...). **Đừng train full dataset khi chưa qua được bài này.**

```python
model.train()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(300):
    opt.zero_grad(); loss = model.loss(batch); loss.backward(); opt.step()
    if step % 50 == 0: print(step, loss.item())
```

**🤖 Prompt:**
> "Viết `model.py` theo mô tả. Viết `scripts/overfit_one_batch.py` lấy 1 batch 8 câu từ train, train 300 bước, in loss mỗi 50 bước và in dự đoán vs nhãn đúng của câu đầu. Nếu loss không giảm xuống < 0.1, hãy tìm bug."

---

## BƯỚC 10 — Vòng huấn luyện

### Mục tiêu
Script `scripts/train_bilstm.py` huấn luyện, đánh giá dev mỗi epoch, lưu checkpoint tốt nhất theo **F1 dev**.

### Tư duy về siêu tham số (điểm xuất phát đã được dùng phổ biến)
| Tham số | Giá trị khởi điểm | Vì sao |
|---|---|---|
| Optimizer | Adam, lr = 1e-3 (hoặc SGD momentum lr 0.01–0.015 cho BiLSTM-CRF cổ điển) | Adam dễ hội tụ hơn cho người mới |
| Batch size | 32 | Cân bằng ổn định/tốc độ |
| Hidden | 256/chiều, 2 tầng | Theo đặc tả nhóm |
| Dropout | 0.33–0.5 | Chống overfit trên dữ liệu nhỏ |
| Gradient clipping | 5.0 | LSTM dễ bị bùng nổ gradient |
| Early stopping | patience 5–10 theo **F1 dev** | Dừng khi dev không cải thiện |
| Seed | cố định, và chạy 3 seed khác nhau để báo cáo mean ± std | Kết quả đáng tin |

> Đây là điểm khởi đầu, **không phải chân lý**; hãy tinh chỉnh trên dev.

### Config: `configs/bilstm_crf.yaml`
```yaml
data:
  train: data/processed/word/train.conll
  dev:   data/processed/word/dev.conll
  test:  data/processed/word/test.conll
  lower_words: true
  max_word_len: 40
embedding:
  path: null          # đường dẫn file pretrained; null = khởi tạo ngẫu nhiên
  binary: false
  dim: 300
  freeze: false
model:
  use_char: true
  char_dim: 30
  char_filters: 50
  hidden: 256
  num_layers: 2
  dropout: 0.33
  word_dropout: 0.05
train:
  epochs: 50
  batch_size: 32
  lr: 0.001
  clip: 5.0
  patience: 7
  seed: 42
  out_dir: checkpoints/bilstm_crf
```

### Code: `scripts/train_bilstm.py`
```python
import argparse, json, random
from pathlib import Path
import numpy as np, torch, yaml
from tqdm import tqdm
from seqeval.metrics import f1_score
from seqeval.scheme import IOB2

from src.data_loader.conll_dataset import read_conll, build_vocabs, NERDataset, make_loader
from src.data_loader.embeddings import load_pretrained, build_embedding_matrix
from src.models.bilstm_crf.model import BiLSTMCRF


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, loader, id_to_tag, device):
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        preds = model.predict(batch)
        for b, p in enumerate(preds):
            n = len(p)
            y_true.append([id_to_tag[i] for i in batch["tags"][b, :n].tolist()])
            y_pred.append([id_to_tag[i] for i in p])
    f1 = f1_score(y_true, y_pred, mode="strict", scheme=IOB2)   # span-level, strict
    return f1, y_true, y_pred


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = cfg["data"]
    train, dev, test = (read_conll(d[k]) for k in ("train", "dev", "test"))
    wv, cv, tag2id, id2tag = build_vocabs(train, lower_words=d["lower_words"])
    print(f"vocab word={len(wv)} char={len(cv)} tags={len(tag2id)}")

    emb = None
    e = cfg["embedding"]
    if e["path"]:
        kv = load_pretrained(e["path"], e["binary"])
        emb, stats = build_embedding_matrix(wv, kv, e["dim"])
        print("embedding coverage:", stats)

    mk = lambda s, sh: make_loader(NERDataset(s, wv, cv, tag2id, d["lower_words"], d["max_word_len"]),
                                   cfg["train"]["batch_size"], sh)
    tr_l, dv_l, te_l = mk(train, True), mk(dev, False), mk(test, False)

    m = cfg["model"]
    model = BiLSTMCRF(len(wv), len(tag2id), n_chars=len(cv), word_dim=e["dim"], emb_matrix=emb,
                      freeze_emb=e["freeze"], char_dim=m["char_dim"], char_filters=m["char_filters"],
                      use_char=m["use_char"], hidden=m["hidden"], num_layers=m["num_layers"],
                      dropout=m["dropout"], word_dropout=m["word_dropout"]).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg["train"]["lr"])

    out = Path(cfg["train"]["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    best, bad = -1.0, 0
    for ep in range(1, cfg["train"]["epochs"] + 1):
        model.train(); tot = 0.0
        for batch in tqdm(tr_l, desc=f"epoch {ep}", leave=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            loss = model.loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["clip"])
            opt.step()
            tot += loss.item()
        f1, _, _ = evaluate(model, dv_l, id2tag, device)
        print(f"ep {ep:02d} | train loss {tot/len(tr_l):.4f} | dev F1 {f1:.4f}")
        if f1 > best:
            best, bad = f1, 0
            torch.save({"model": model.state_dict(), "cfg": cfg,
                        "word_vocab": wv.itos, "char_vocab": cv.itos, "tag_to_id": tag2id}, out / "best.pt")
        else:
            bad += 1
            if bad >= cfg["train"]["patience"]:
                print("early stop"); break

    # ---- đánh giá cuối trên test bằng checkpoint tốt nhất ----
    ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    f1, y_true, y_pred = evaluate(model, te_l, id2tag, device)
    print(f"BEST dev F1 {best:.4f} | TEST F1 {f1:.4f}")

    # file dự đoán theo chuẩn nhóm: Token \t True \t Pred
    with open(out / "test_pred.tsv", "w", encoding="utf-8") as f:
        for (toks, _), t, p in zip(test, y_true, y_pred):
            for tok, a, b in zip(toks, t, p):
                f.write(f"{tok}\t{a}\t{b}\n")
            f.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/bilstm_crf.yaml")
    main(ap.parse_args().config)
```

> 📌 Lưu ý: chọn checkpoint **bằng dev**, báo cáo **một lần duy nhất trên test**. Không bao giờ chỉnh siêu tham số dựa trên test.
> 📌 `torch.load` ở một số phiên bản PyTorch mới có tham số `weights_only`; checkpoint của ta chứa list/dict thuần nên thường ổn, nếu gặp cảnh báo/lỗi thì đọc tài liệu phiên bản bạn đang dùng.

**🤖 Prompt:**
> "Viết `scripts/train_bilstm.py` và `configs/bilstm_crf.yaml` theo mô tả. Chạy 2 epoch trên dữ liệu nhỏ (cắt 500 câu) để kiểm tra pipeline end-to-end không lỗi. Sau đó giải thích từng dòng của vòng train cho tôi, đặc biệt `clip_grad_norm_` và vì sao chọn checkpoint theo dev F1."

---

## BƯỚC 11 — Đánh giá đúng cách & kế hoạch ablation

### Vì sao span-level F1 (strict)?
Ví dụ câu có thực thể `Đại học Quốc gia Hà Nội` (ORG, 5 token). Mô hình đoán đúng 4/5 token nhưng cắt mất `Nội`:
- **Token accuracy** ≈ rất cao (4 đúng/5) → "đẹp" nhưng **gây hiểu lầm**.
- **Span-level strict:** thực thể bị coi là **sai** (sai ranh giới) → phản ánh đúng chất lượng trích xuất.

Đó là lý do nhóm quy định dùng `seqeval` ở chế độ strict; hàm chung `metrics.py` do TV2 viết, bạn chỉ cần **xuất file dự đoán đúng định dạng** để nó chấm.

### Bảng ablation đề xuất (mỗi dòng chạy ≥ 3 seed, báo cáo mean ± std)
| # | Thí nghiệm | Câu hỏi trả lời |
|---|---|---|
| 1 | word-only, embedding ngẫu nhiên, softmax (không CRF) | Baseline thấp nhất |
| 2 | + CRF | CRF đóng góp bao nhiêu? |
| 3 | + pretrained word2vec (fine-tune) | Pretrained giúp bao nhiêu? |
| 4 | #3 nhưng freeze embedding | Fine-tune hay freeze tốt hơn? |
| 5 | + Char-CNN | Char giúp bao nhiêu, nhất là trên OOV? |
| 6 | Char-CNN vs Char-BiLSTM | Cái nào tốt/nhanh hơn? |
| 7 | CRF + ràng buộc BIO | Có thêm gì không? |
| 8 | syllable-level vs word-level | Đơn vị token nào tốt hơn? |

Tách riêng F1 **trên thực thể chứa từ OOV** (không có trong train) để chứng minh giá trị của char embedding — đây là phân tích có chiều sâu mà báo cáo nên có.

**🤖 Prompt:**
> "Viết `scripts/analyze_oov.py`: đọc `test_pred.tsv` và file train, tính span-level F1 riêng cho (a) thực thể mà tất cả từ đều có trong train, (b) thực thể có ít nhất một từ OOV. In bảng so sánh. Giải thích kết quả."

---

## BƯỚC 12 — Suy luận trên câu mới (phục vụ demo Streamlit của TV3)

Quy tắc sống còn: **tiền xử lý lúc suy luận phải giống hệt lúc train** (NFC → tách từ cùng công cụ → lowercase → tra đúng vocab đã lưu trong checkpoint).

```python
def predict_sentence(text, model, wv, cv, id2tag, segmenter, device, lower=True):
    from src.data_loader.conll_dataset import normalize_text, NERDataset, make_collate
    text = normalize_text(text)
    tokens = segmenter(text)                       # ví dụ pyvi: ViTokenizer.tokenize(text).split()
    ds = NERDataset([(tokens, ["O"] * len(tokens))], wv, cv, {"O": 0}, lower)
    batch = make_collate()([ds[0]])
    batch = {k: v.to(device) for k, v in batch.items()}
    pred = model.predict(batch)[0]
    return list(zip(tokens, [id2tag[i] for i in pred]))
```

Khi khôi phục vocab từ checkpoint, bạn lưu `itos` nên cần dựng lại `Vocab` từ list (thêm một classmethod `from_itos`). Đây là bài tập nhỏ cho bạn/agent.

---

## 🛠️ Checklist debug khi mọi thứ "không chạy"

| Triệu chứng | Nguyên nhân thường gặp |
|---|---|
| Loss = `nan` | lr quá lớn; quên clip gradient; câu độ dài 0; embedding chứa NaN |
| Loss không giảm | mask sai (tất cả False); nhãn lệch hàng với token; quên `opt.zero_grad()`; chưa qua được "overfit 1 batch" |
| Dev F1 ≈ 0 nhưng loss giảm | lúc eval dùng sai id↔tag; so sánh nhầm padding; scheme IOB1/IOB2 không khớp |
| Dev F1 cao, test F1 thấp hẳn | rò rỉ dev/train; vocab dùng cả dev; khác miền giữa dev và test |
| Embedding coverage thấp | lệch tokenization (âm tiết vs từ ghép), lowercase, NFC/NFD |
| Lỗi `lengths` trong pack | `lengths` phải là tensor CPU, int64, ≥ 1 |
| OOM | giảm batch; cắt câu > 150 token; giảm `max_word_len` |
| Kết quả mỗi lần chạy mỗi khác | chưa set seed; báo cáo nhiều seed là bình thường |

---

## ✅ Câu hỏi tự kiểm tra (trả lời bằng lời của bạn, không nhìn tài liệu)

1. Dữ liệu `O, I-PER` có hợp lệ BIO không? CRF giúp tránh điều đó như thế nào?
2. Vì sao NFC quan trọng với tiếng Việt? Nếu bỏ qua thì lỗi sẽ xuất hiện ở đâu?
3. Vì sao vocab chỉ được xây từ train? Điều gì xảy ra với từ ở test không có trong vocab?
4. Word2Vec khác FastText ở điểm nào? Khi nào FastText có lợi hơn?
5. Mask được dùng ở những chỗ nào trong pipeline, và nếu quên mask ở CRF thì loss bị sai thế nào?
6. `log Z` tính bằng thuật toán nào, độ phức tạp là bao nhiêu so với liệt kê hết? (Gợi ý: `O(N·K²)` vs `O(K^N)`)
7. Max-pooling trong Char-CNN làm mất thông tin gì? Char-BiLSTM bù đắp thế nào?
8. Vì sao word dropout giúp mô hình tốt hơn trên từ OOV?
9. Tại sao chọn checkpoint theo dev F1 và chỉ chạm vào test một lần?
10. Token accuracy 95% có nghĩa là NER tốt không? Cho ví dụ phản biện.

---

## 🗺️ Lộ trình thời gian gợi ý

| Giai đoạn | Việc | Sản phẩm bàn giao cho nhóm |
|---|---|---|
| Tuần 1 | Bước 1–3 | `data/processed/{syllable,word}/` sạch + thống kê EDA (**TV2, TV3 đang chờ cái này!**) |
| Tuần 2 | Bước 4–6, bước 8 + test brute-force | CRF pass test; embedding matrix + coverage |
| Tuần 3 | Bước 7, 9, 10 | Mô hình overfit được 1 batch; huấn luyện đầy đủ |
| Tuần 4 | Bước 11–12 | Bảng ablation, file `test_pred.tsv`, checkpoint cho demo |

> 🎯 **Ưu tiên ưu điểm giao diện nhóm:** giao sớm thư mục dữ liệu chuẩn (tuần 1) và định dạng file dự đoán `Token \t True \t Pred`, vì hai thành viên còn lại phụ thuộc vào đó.

---

## 📚 Tài liệu đọc thêm (nguồn gốc kiến trúc)
- Lample et al., 2016 — *Neural Architectures for Named Entity Recognition* (BiLSTM-CRF + char-BiLSTM).
- Ma & Hovy, 2016 — *End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF* (Char-CNN).
- Huang, Xu, Yu, 2015 — *Bidirectional LSTM-CRF Models for Sequence Tagging*.
- Chiu & Nichols, 2016 — *Named Entity Recognition with Bidirectional LSTM-CNNs*.

> Khi viết báo cáo: kết quả trong các bài trên là trên tiếng Anh/CoNLL-2003. **Đừng suy ra** mức cải thiện tương tự trên tiếng Việt — hãy dựa vào bảng ablation của chính nhóm.

---

### Cách dùng file này với coding agent (quy trình đề xuất)
1. Đưa agent **chỉ một bước** mỗi lần (copy prompt của bước đó).
2. Yêu cầu agent **giải thích code trước, rồi mới chạy**.
3. Tự trả lời các câu "Tự kiểm tra" trước khi cho agent chạy test.
4. Khi test fail, hỏi agent *"vì sao"* trước khi hỏi *"sửa thế nào"*.
5. Commit sau mỗi bước qua được test.
