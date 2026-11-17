# TÀI LIỆU ĐẶC TẢ THIẾT KẾ HỆ THỐNG & NGHIÊN CỨU THỰC NGHIỆM
## ĐỀ TÀI: NHẬN DẠNG THỰC THỂ CÓ TÊN (NER) TIẾNG VIỆT
**Môn học:** Học sâu (Deep Learning) - Trường Đại học Công nghệ (VNU-UET)  
**Nhóm thực hiện:** 3 thành viên  
**Định hướng:** So sánh thực nghiệm 3 trường phái (BiLSTM-CRF Truyền thống vs. Pretrained Transformers vs. LLMs)  
**Phiên bản:** 2.0 (Cập nhật theo phân công chuẩn hóa & tinh gọn kiến trúc Web Demo)  

---

## 1. TỔNG QUAN ĐỀ TÀI & MỤC TIÊU NGHIÊN CỨU

### 1.1. Bài toán
Nhận diện thực thể có tên (Named Entity Recognition - NER) là bài toán gán nhãn chuỗi (Sequence Labeling). Cho một câu văn bản tiếng Việt $X = (x_1, x_2, \dots, x_N)$, mục tiêu là dự đoán chuỗi nhãn $Y = (y_1, y_2, \dots, y_N)$ theo định dạng chuẩn **BIO** (hoặc IOB2) nhằm trích xuất các thực thể:
* **PER (Person):** Tên người.
* **LOC (Location):** Địa danh, vị trí địa lý.
* **ORG (Organization):** Tổ chức, cơ quan, doanh nghiệp.
* **MISC (Miscellaneous):** Các thực thể khác (ngày tháng, sự kiện...).
* **O (Outside):** Token không thuộc thực thể.

### 1.2. Mục tiêu so sánh 3 trường phái
Hệ thống được thiết kế để giải quyết và so sánh trực diện 3 phương pháp tiếp cận:
1. **Mô hình chuỗi truyền thống (From Scratch):** BiLSTM-CRF kết hợp Word Embedding và Character Embedding (Char-CNN / Char-LSTM).
2. **Mô hình tiền huấn luyện ngữ cảnh (Pretrained Transformers):** PhoBERT và XLM-RoBERTa (fine-tune phân loại token, thử nghiệm thêm CRF head).
3. **Mô hình ngôn ngữ lớn (LLM In-Context Learning):** Khảo sát khả năng Zero-shot và Few-shot NER của LLM thông qua Prompting và đánh giá đối chuẩn.

### 1.3. Tập dữ liệu thực nghiệm
* **VLSP 2016 / 2018 NER:** Bộ dữ liệu chuẩn mực cho tiếng Việt (đánh giá tổng quát).
* **PhoNER_COVID19:** Bộ dữ liệu miền chuyên sâu (thực thể y tế, địa điểm, bệnh nhân...).
* **Khảo sát mở rộng:** So sánh hiệu năng giữa cấp độ **Âm tiết (Syllable-level)** và cấp độ **Từ ghép (Word-level)**.

---

## 2. KIẾN TRÚC TỔNG THỂ HỆ THỐNG

Thay vì xây dựng hệ sinh thái microservices cồng kềnh với FastAPI và Docker, hệ thống được thiết kế tinh gọn theo **hướng nghiên cứu & thử nghiệm học sâu**, xoay quanh một pipeline đánh giá thống nhất và một Web Demo so sánh trực quan (Side-by-Side).

```mermaid
graph TD
    subgraph DATA_PIPELINE ["1. Quản lý & Tiền xử lý Dữ liệu (Thành viên 1)"]
        Raw["Dữ liệu thô (VLSP / PhoNER)"]
        Norm["Chuẩn hóa Unicode NFC"]
        Split["Tách âm tiết vs. Tách từ (VnCoreNLP/pyvi)"]
        CoNLL["Xuất chuẩn CoNLL BIO (train/dev/test)"]
        Raw --> Norm --> Split --> CoNLL
    end

    subgraph MODELS ["2. Ba Nhánh Mô Hình Thực Nghiệm"]
        M1["Nhánh 1: BiLSTM-CRF From Scratch<br>(Char-CNN + Word Embed + CRF)<br><i>Thành viên 1 phụ trách</i>"]
        M2["Nhánh 2: Pretrained Transformers<br>(PhoBERT / XLM-R Token Classifier)<br><i>Thành viên 2 phụ trách</i>"]
        M3["Nhánh 3: LLM In-Context Learning<br>(Zero/Few-shot Prompt + Parser)<br><i>Thành viên 3 phụ trách</i>"]
    end

    subgraph EVALUATION ["3. Hạ tầng Đánh giá & Error Analysis (TV2 & TV3)"]
        SeqEval["Hạ tầng Seqeval chuẩn<br>(Span-level Micro/Macro F1)<br><i>Thành viên 2 phụ trách</i>"]
        Wandb["Logging W&B / TensorBoard"]
        ErrAnalysis["Error Analysis: Boundary, OOV, Hallucination<br>Latency & Resource Benchmark<br><i>Thành viên 3 phụ trách</i>"]
    end

    subgraph DEMO ["4. Web Demo Trực Quan Side-by-Side (Thành viên 3)"]
        Streamlit["Streamlit Web UI<br>(Hiển thị 3 cột so sánh trực tiếp trên 1 câu)"]
    end

    CoNLL --> M1
    CoNLL --> M2
    CoNLL --> M3
    M1 --> SeqEval
    M2 --> SeqEval
    M3 --> SeqEval
    SeqEval --> Wandb
    SeqEval --> ErrAnalysis
    M1 -.-> Streamlit
    M2 -.-> Streamlit
    M3 -.-> Streamlit
```

---

## 3. THIẾT KẾ CHI TIẾT 3 NHÁNH MÔ HÌNH & PHÂN CÔNG TRÁCH NHIỆM

### 3.1. Nhánh 1: BiLSTM-CRF from Scratch & Dữ liệu Nền tảng
* **Người phụ trách:** **Thành viên 1**
* **Vị trí code:** `src/models/bilstm_crf/` và `src/data_loader/`

#### A. Kiến trúc kỹ thuật BiLSTM-CRF
1. **Character Embedding Layer:**
   * Mỗi từ được biểu diễn bởi chuỗi ký tự. Sử dụng **Char-CNN** (1D Convolution + Max-Pooling) hoặc **Char-BiLSTM** để trích xuất vector đặc trưng hình thái ký tự (bắt được quy tắc viết hoa, tiền tố, hậu tố tiếng Việt).
2. **Word Embedding Layer:**
   * Sử dụng Pre-trained FastText hoặc Word2Vec tiếng Việt (kích thước vector $d_{word} = 300$).
3. **Bộ ghép nối đầu vào:**
   $$x_t = [\text{WordEmbedding}(w_t) \,;\, \text{CharEmbedding}(w_t)]$$
4. **BiLSTM Contextual Encoder:**
   * 2 tầng BiLSTM 2 chiều (Hidden dimension = 256, Dropout = 0.33) để học phụ thuộc hai chiều trong câu:
   $$h_t = [\overrightarrow{h_t} \,;\, \overleftarrow{h_t}]$$
5. **Tự cài đặt lớp Linear-Chain CRF:**
   * *Forward-Backward Algorithm:* Tính hàm phân phối xác suất toàn cục $Z(X)$ (partition function) qua quy hoạch động trên không gian Log-space để tránh tràn số (underflow).
   * *Loss function:* Negative Log-Likelihood:
     $$\mathcal{L} = -\log P(y^*|X) = -\left( s(X, y^*) - \log \sum_{\tilde{y}} \exp(s(X, \tilde{y})) \right)$$
   * *Viterbi Decoding:* Tìm đường đi nhãn tối ưu $\arg\max_y s(X, y)$ khi suy luận.
   * *Masking & Padding:* Tự xử lý tensor mask cho các chuỗi có độ dài khác nhau trong mini-batch.

#### B. Trách nhiệm Dữ liệu Nền tảng
* Tải và tiền xử lý bộ dữ liệu gốc (VLSP 2016/2018, PhoNER_COVID19).
* Chuẩn hóa Unicode NFC toàn bộ tập dữ liệu.
* Xây dựng dữ liệu ở cả 2 cấp độ:
  * `data/processed/syllable/`: Cấp độ âm tiết (raw tokens).
  * `data/processed/word/`: Cấp độ từ ghép (tách từ bằng `pyvi` hoặc `VnCoreNLP RDRSegmenter`, ghép từ bằng dấu gạch dưới `_`).
* Đóng gói tập train/dev/test theo chuẩn CoNLL format:
  ```
  Nguyễn_Văn_A    B-PER
  làm_việc        O
  tại             O
  Hà_Nội          B-LOC
  ```

---

### 3.2. Nhánh 2: Pretrained Transformers & Hạ tầng Đánh giá
* **Người phụ trách:** **Thành viên 2**
* **Vị trí code:** `src/models/pretrained/`, `src/evaluation/`, `scripts/train_phobert.py`

#### A. Kiến trúc Mô hình Pretrained
1. **Mô hình cốt lõi:**
   * **PhoBERT (`vinai/phobert-base-v2`):** Nhận đầu vào là chuỗi đã tách từ ghép (Word-level).
   * **XLM-RoBERTa (`xlm-roberta-base`):** Nhận đầu vào là chuỗi âm tiết tự nhiên (Syllable-level).
2. **Subword & Token Alignment:**
   * Xử lý thuật toán đồng bộ nhãn khi Tokenizer chia 1 từ thành nhiều subwords (BPE/SentencePiece).
   * Gán nhãn cho subword đầu tiên, các subword tiếp theo mang nhãn `-100` để bỏ qua tính loss trong PyTorch.
3. **Thử nghiệm nâng cao:**
   * So sánh giữa: **Linear Classification Head** (Cross-Entropy loss tiêu chuẩn) vs. **CRF Head** đặt trên đỉnh Transformer.
   * So sánh giữa: **Đóng băng (Freeze) Transformer Backbone** vs. **Full Fine-tuning**.

#### B. Trách nhiệm Hạ tầng Đánh giá (Metrics & Experiment Logging)
* Xây dựng script đánh giá dùng chung `src/evaluation/metrics.py` dựa trên thư viện `seqeval`.
* **Quy chuẩn đánh giá:** Tuyệt đối không đánh giá theo Token-level Accuracy mà phải dùng **Span-level F1 (Strict Match)**:
  * Một thực thể chỉ được tính là đúng nếu đúng cả ranh giới từ đầu đến từ cuối VÀ đúng loại nhãn.
  * Báo cáo chi tiết: Precision, Recall, F1 theo từng nhãn (`PER`, `LOC`, `ORG`, `MISC`) và Macro/Micro F1.
* Tích hợp theo dõi thí nghiệm tự động bằng **Weights & Biases (W&B)**: Lưu biểu đồ train/val loss, learning rate scheduler và checkpoint tốt nhất.

---

### 3.3. Nhánh 3: LLM In-Context Learning, Phân tích Lỗi & Web Demo
* **Người phụ trách:** **Thành viên 3**
* **Vị trí code:** `src/llm_experiments/`, `app/`

#### A. Thí nghiệm LLM In-Context Learning
1. **Thiết kế Prompt:**
   * **Zero-shot Prompt:** Đưa ngữ cảnh, định nghĩa các thực thể và yêu cầu mô hình trích xuất.
   * **Few-shot Prompt:** Cung cấp từ 3 đến 5 ví dụ mẫu tiếng Việt chuẩn mực.
   * Định dạng đầu ra mong muốn: Cấu trúc JSON chuẩn hoặc chuỗi gán nhãn để dễ phân tích cú pháp.
2. **Output Parsing Module (`src/llm_experiments/parser.py`):**
   * Chuyển đổi phản hồi tự nhiên/JSON của LLM về lại chuỗi BIO token-level khớp với tập test gốc để đưa vào `seqeval` tính điểm F1 công bằng với BiLSTM và PhoBERT.
   * Xử lý ngoại lệ: Retry logic khi LLM sinh sai định dạng, rate-limit API.

#### B. Phân tích Lỗi Chuyên Sâu (Error Analysis) & So sánh Hiệu năng
* **Phân loại lỗi định lượng:**
  * *Boundary Error:* Bắt đúng loại nhưng thiếu hoặc thừa từ (ví dụ: *"Đại học Quốc gia"* thay vì *"Đại học Quốc gia Hà Nội"*).
  * *Type Error:* Xác định đúng ranh giới nhưng gán sai nhãn (ví dụ: gán `LOC` cho một `ORG`).
  * *OOV (Out-of-vocabulary) Analysis:* Đánh giá khả năng nhận diện các thực thể mới không xuất hiện trong tập train.
  * *Hallucination Analysis:* Thống kê các trường hợp LLM tự bịa thực thể không có trong câu gốc.
* **So sánh tài nguyên & Độ trễ (Benchmark):**
  * Đo đạc thời gian suy luận trung bình trên mỗi câu (Latency ms/sample).
  * Đo bộ nhớ GPU/RAM tiêu thụ giữa 3 phương pháp.

#### C. Thiết kế Web Demo Side-by-Side (Streamlit)
* **Triết lý thiết kế:** Không dùng API FastAPI, nạp trực tiếp mô hình hoặc kết quả dự đoán vào Streamlit.
* **Giao diện chia 3 cột so sánh đồng thời:**
  ```
  +---------------------------------------------------------------------------------+
  |                             VIETNAMESE NER DEMO                                 |
  +---------------------------------------------------------------------------------+
  | [Nhập câu tiếng Việt...]  hoặc chọn nhanh: [Ví dụ 1]  [Ví dụ 2]  [Ví dụ 3]      |
  +-----------------------+--------------------------------+------------------------+
  |  CỘT 1: BiLSTM-CRF    |      CỘT 2: PhoBERT-CRF        |      CỘT 3: LLM        |
  |  (From scratch)       |      (Pretrained SOTA)         |   (Few-shot Prompt)    |
  +-----------------------+--------------------------------+------------------------+
  | Highlight thực thể    | Highlight thực thể             | Highlight thực thể     |
  | Tốc độ: 12ms          | Tốc độ: 45ms                   | Tốc độ: 1200ms         |
  | Nhận xét: Cắt cụt...  | Nhận xét: Nhận diện chuẩn xác  | Nhận xét: Nhận thừa... |
  +-----------------------+--------------------------------+------------------------+
  ```
* **Kịch bản phục vụ thuyết trình 90 giây:**
  * Tạo sẵn 3 nút bấm ví dụ điển hình (Presets):
    * *Preset 1 (Câu chuẩn/Dễ):* Cả 3 mô hình đều dự đoán đúng.
    * *Preset 2 (Thực thể dài, ranh giới phức tạp):* PhoBERT dự đoán đúng, BiLSTM bị cắt cụt ranh giới.
    * *Preset 3 (Thực thể mới/Out-of-domain):* Thấy được điểm mạnh suy luận ngữ cảnh của LLM và hiện tượng ảo giác nếu có.

---

## 4. CẤU TRÚC MÃ NGUỒN CHUẨN HÓA

```
VietnameseNER/
├── data/                                # Quản lý dữ liệu (Git ignored)
│   ├── raw/                             # Dữ liệu gốc (VLSP, PhoNER)
│   ├── processed/                       # Dữ liệu chuẩn CoNLL BIO
│   │   ├── syllable/                    # Cấp độ âm tiết (train/dev/test.conll)
│   │   └── word/                        # Cấp độ từ ghép (train/dev/test.conll)
│   └── download_data.py                 # Script tải dữ liệu tự động
│
├── configs/                             # File cấu hình tham số YAML
│   ├── bilstm_crf.yaml                  # Config BiLSTM (embedding dim, hidden, lr...)
│   ├── phobert.yaml                     # Config PhoBERT (batch size, warmup, lr...)
│   └── xlm_r.yaml                       # Config XLM-R
│
├── src/                                 # Thư viện mã nguồn lõi
│   ├── data_loader/                     # [TV1] Đọc CoNLL, build vocab, align tokens
│   │   ├── conll_dataset.py
│   │   └── token_alignment.py
│   ├── models/                          
│   │   ├── bilstm_crf/                  # [TV1] Tự code from scratch
│   │   │   ├── char_encoder.py          # Char-CNN / Char-LSTM
│   │   │   ├── crf.py                   # Forward-backward & Viterbi decoding
│   │   │   └── model.py                 # Kiến trúc tổng hợp BiLSTM-CRF
│   │   └── pretrained/                  # [TV2] Hugging Face wrappers
│   │       └── transformer_ner.py       # PhoBERT / XLM-R (+ optional CRF)
│   ├── evaluation/                      # [TV2] Đánh giá chung
│   │   └── metrics.py                   # Wrapper tính Span-level F1 qua Seqeval
│   └── llm_experiments/                 # [TV3] Thí nghiệm LLM
│       ├── prompts/                     # Zero-shot, Few-shot templates
│       ├── run_llm_eval.py              # Script gọi API LLM
│       └── parser.py                    # Chuyển đổi JSON/Text về BIO token
│
├── scripts/                             # Scripts thực thi thí nghiệm
│   ├── train_bilstm.py                  # [TV1] Huấn luyện BiLSTM-CRF
│   ├── train_phobert.py                 # [TV2] Huấn luyện PhoBERT
│   └── evaluate_all.py                  # Chạy đánh giá và xuất bảng so sánh tổng hợp
│
├── app/                                 # [TV3] Web Demo phục vụ thuyết trình
│   ├── app.py                           # Ứng dụng Streamlit hiển thị 3 cột side-by-side
│   └── utils.py                         # Hàm render HTML highlight nhãn theo màu
│
├── notebooks/                           # Jupyter Notebook phục vụ EDA và trực quan
│   └── data_analysis.ipynb
│
├── checkpoints/                         # Trọng số mô hình đã huấn luyện (.pt)
├── outputs/                             # Kết quả dự đoán, ma trận nhầm lẫn
├── requirements.txt                     # Thư viện phụ thuộc
└── README.md                            # Hướng dẫn tái lập thực nghiệm
```

---

## 5. KẾ HOẠCH PHỐI HỢP & TIÊU CHÍ NGHIỆM THU ĐỒ ÁN

### 5.1. Điểm mấu chốt cần thống nhất (Interfaces)
1. **Thống nhất Tokenization (Tuần 1 - 2):**
   * TV1 chịu trách nhiệm cung cấp 2 thư mục sạch `data/processed/syllable/` và `data/processed/word/`.
   * TV2 và TV3 phải dùng chung tập test được xuất ra từ đây để đảm bảo F1 so sánh trên cùng một mẫu số.
2. **Thống nhất Hàm đánh giá (`metrics.py`):**
   * Cả 3 thành viên khi xuất file dự đoán (Prediction output) đều phải có định dạng 2 cột: `Token \t True_Tag \t Pred_Tag`.
   * Toàn bộ bảng kết quả trong báo cáo cuối kỳ đều được sinh ra từ cùng 1 hàm trong `src/evaluation/metrics.py`.

### 5.2. Tiêu chí nghiệm thu (Checklist báo cáo môn học)
- [ ] **Baseline hoàn chỉnh:** Tự cài đặt thành công BiLSTM-CRF có Char-Embedding và Viterbi Decoding, chạy hội tụ trên tập dữ liệu.
- [ ] **Mô hình Pretrained vượt trội:** PhoBERT/XLM-R được tinh chỉnh chuẩn mực, đạt kết quả F1 cao hơn rõ rệt so với Baseline.
- [ ] **Thí nghiệm LLM có cơ sở khoa học:** Có phân tích rõ ưu/nhược điểm của In-Context Learning (tốc độ, chi phí, khả năng bắt thực thể hiếm vs hiện tượng hallucination).
- [ ] **Báo cáo định lượng chi tiết:** Bảng so sánh Span-level F1, độ trễ suy luận (latency), bộ nhớ, và biểu đồ phân tích lỗi (Error Analysis).
- [ ] **Demo trực quan:** Ứng dụng Streamlit chạy mượt mà, hiển thị đồng thời 3 mô hình cạnh nhau với các kịch bản chuẩn bị sẵn trong 90 giây.
