# Bộ câu hỏi ôn tập vấn đáp — VietnameseNER (Đề tài 7)

## Lộ trình 6 phần
1. **Tổng quan & Dữ liệu** (bài toán NER, `PhoNER_COVID19`, IOB2, word vs. syllable)
2. **Pipeline dữ liệu & Tiền xử lý** (CoNLL, NFC, Vocab, `PAD`/`UNK`/`O`, `mask`)
3. **Nhánh 1 — BiLSTM-CRF tự cài đặt** (Word/Char encoder, BiLSTM, CRF, Forward/Viterbi, training)
4. **Nhánh 2 — Pretrained Transformers** (PhoBERT vs. XLM-R, subword alignment, Linear vs. CRF, frozen vs. fine-tune)
5. **Nhánh 3 — LLM In-Context Learning** (Zero-shot vs. Few-shot, parser JSON → IOB2, phân tích lỗi)
6. **Đánh giá & Kết quả thực nghiệm** (Strict F1 `seqeval`, OOV vs. In-Vocab, trade-off tốc độ/độ chính xác, Streamlit demo)

---

## Phần 1 — Tổng quan & Dữ liệu

### Câu 1
> Bạn hãy giới thiệu ngắn gọn trong 1–2 phút về mục tiêu dự án **VietnameseNER**: bài toán đầu vào/đầu ra là gì, nhóm bạn triển khai và so sánh những hướng tiếp cận nào, và dùng bộ dữ liệu nào?

**Ý chính cần trả lời:**
- **Đầu vào / Đầu ra:** Đầu vào là chuỗi token tiếng Việt; đầu ra là chuỗi nhãn **IOB2 (BIO)** cho từng token để trích xuất các span thực thể thuộc **10 loại nhãn** y tế/COVID-19.
- **3 hướng tiếp cận đối chiếu:**
  1. **BiLSTM-CRF** (tự cài đặt từ đầu: Word Embedding + Char-CNN/Char-BiLSTM + BiLSTM 2 lớp + Linear-Chain CRF).
  2. **Pretrained Transformers:** **PhoBERT** (`vinai/phobert-base-v2`, mức từ) và **XLM-RoBERTa** (`xlm-roberta-base`, mức âm tiết & mức từ).
  3. **LLM In-Context Learning:** **Gemini 3.5 Flash Lite** (Zero-shot và Few-shot trên toàn bộ 3.000 câu test).
- **Bộ dữ liệu `PhoNER_COVID19`:** Gồm **3 tập** — Train (**5.027 câu**), Dev (**2.000 câu**, dùng chọn checkpoint và tinh chỉnh siêu tham số), Test (**3.000 câu**, 11.735 thực thể, chỉ chấm điểm cuối cùng).
- **Độ đo:** **Strict Span-level F1** (Precision, Recall, Micro F1, Macro F1), **In-Vocab vs. OOV F1** và **Latency (ms/câu)**.

---

### Câu 2
> Trong `PhoNER_COVID19`, dữ liệu có hai phiên bản là **word-level** và **syllable-level**, cùng hệ nhãn **IOB2** cho **10 loại thực thể**.
> 1. Sự khác biệt giữa `word-level` và `syllable-level` trong tiếng Việt là gì? (Cho 1 ví dụ cụ thể).
> 2. Hệ nhãn IOB2 hoạt động thế nào, và tại sao phải dùng IOB2 thay vì chỉ gán trực tiếp tên thực thể (`LOCATION`, `NAME`, ...) cho từng token?
> 3. Bạn kể tên một số loại thực thể đặc trưng của `PhoNER_COVID19` và cho biết có thực thể nào chỉ dài 1 token nên gần như không có nhãn `I-` không?

**Ý chính cần trả lời:**
1. **Word-level vs. Syllable-level:**
   - **Syllable-level:** mỗi tiếng cách nhau bởi dấu cách là 1 token, ví dụ `["Bệnh", "viện", "Bạch", "Mai"]` (4 token).
   - **Word-level:** các âm tiết thuộc cùng một từ ghép được nối bằng dấu `_` (qua tách từ), ví dụ `["Bệnh_viện", "Bạch_Mai"]` (2 token). `PhoBERT` cần đầu vào **word-level** vì được pretrain trên văn bản đã tách từ.
2. **Hệ nhãn IOB2:**
   - `B-X`: token mở đầu thực thể loại `X`; `I-X`: token tiếp theo thuộc cùng thực thể `X`; `O`: token không thuộc thực thể.
   - Lý do tách `B-X` và `I-X`: để **phân biệt ranh giới khi hai thực thể cùng loại đứng liền kề nhau** (ví dụ `"Hà_Nội Đà_Nẵng"` là `B-LOCATION B-LOCATION` = 2 thực thể riêng, khác với `"Bệnh_viện Bạch_Mai"` là `B-LOCATION I-LOCATION` = 1 thực thể).
3. **10 loại thực thể & thực thể 1 token:**
   - 10 loại: `PATIENT_ID`, `NAME`, `AGE`, `GENDER`, `JOB`, `LOCATION`, `ORGANIZATION`, `SYMPTOM_AND_DISEASE`, `TRANSPORTATION`, `DATE`.
   - Có nhiều thực thể chỉ dài 1 token (ví dụ `GENDER`, `AGE`, `PATIENT_ID`). Riêng **`GENDER`** trong dữ liệu train chỉ có `B-GENDER`, **không có `I-GENDER`** → tổng cộng **20 nhãn** (`O` + 10 `B-*` + 9 `I-*`).

---

## Phần 2 — Pipeline dữ liệu & Tiền xử lý (`src/data_loader/conll_dataset.py`)

### Câu 3
> Trong module đọc và tiền xử lý dữ liệu của nhóm:
> 1. Tại sao khi đọc file CoNLL ta phải chuẩn hóa **Unicode NFC** và chạy hàm `iob1_to_iob2`?
> 2. Khi xây dựng `word_vocab` và `char_vocab`, tại sao chỉ được xây từ tập **train** (không gộp dev/test)? Và tại sao `word_vocab` lại `lower_words=True` trong khi `char_vocab` vẫn **giữ nguyên chữ hoa/thường**?
> 3. Phân biệt ngắn gọn vai trò của **`O`**, **`PAD`** và **`UNK`** (và tại sao cần `mask` khi đưa batch vào mô hình)?

**Ý chính cần trả lời:**
1. **Unicode NFC & `iob1_to_iob2`:**
   - **Unicode NFC:** Tiếng Việt có 2 cách mã hóa dấu (dựng sẵn NFC và tổ hợp NFD — nhìn giống nhau nhưng khác chuỗi byte/ký tự). Chuẩn hóa về NFC giúp tránh cùng một từ/ký tự bị coi là 2 token khác nhau trong vocab và khi so khớp chuỗi.
   - **`iob1_to_iob2`:** Trong IOB1, thực thể có thể bắt đầu bằng `I-X` nếu trước đó là `O` hoặc loại khác; trong IOB2 mọi thực thể đều bắt buộc bắt đầu bằng `B-X`. Hàm đổi `I-X` mở đầu thành `B-X` (và có tính *idempotent*, chạy trên dữ liệu đã là IOB2 sẽ không làm thay đổi gì) để đồng nhất chuẩn cho `CRF` và `seqeval`.
2. **Xây Vocab chỉ từ `train` & `lower_words`:**
   - Chỉ xây từ `train` để **tránh rò rỉ dữ liệu (data leakage)** từ dev/test và phản ánh đúng tình huống thực tế có từ lạ (OOV).
   - `word_vocab` dùng `lower_words=True` (trong BiLSTM) để gom các biến thể hoa/thường (`"Hà_Nội"`, `"hà_nội"`) về cùng 1 ID, giảm độ thưa từ vựng. Ngược lại, `char_vocab` **giữ nguyên hoa/thường** vì chữ viết hoa (như `"BN18"`, `"Bạch_Mai"`) là đặc trưng hình thái cực mạnh để nhận diện tên riêng và mã bệnh nhân.
3. **Phân biệt `O`, `PAD`, `UNK` và `mask`:**
   - **`O`:** Nhãn BIO thật (trong `tag_to_id`, luôn mang `id = 0`) biểu thị token không thuộc thực thể.
   - **`PAD`:** ID kỹ thuật để đệm các câu ngắn cho bằng độ dài câu dài nhất trong batch (tensor hình chữ nhật).
   - **`UNK`:** ID thay thế cho từ không có trong `word_vocab` (OOV); không phải nhãn thực thể và mô hình vẫn dự đoán được nhờ ngữ cảnh BiLSTM + Char-CNN.
   - **`mask`:** Tensor boolean `[B, T]` (`True` = token thật, `False` = `PAD`) để bỏ qua vị trí đệm khi tính loss (CRF/CrossEntropy), giải mã Viterbi và đánh giá.

---

## Phần 3 — Nhánh 1: BiLSTM-CRF tự cài đặt (`src/models/bilstm_crf/`)

### Câu 4
> Trình bày luồng đi của dữ liệu (forward pass) qua từng thành phần trong kiến trúc `BiLSTMCRF` (`model.py`): từ `words`, `chars`, `lengths` cho tới đầu ra `emissions` và nhãn dự đoán. Vai trò của **Char-CNN** và **Word Dropout** là gì?

**Ý chính cần trả lời:**
- **Luồng dữ liệu (`configs/bilstm_crf.yaml`):**
  1. `words` → `Word Embedding` (300d). Khi `training`, áp dụng **Word Dropout (`0.05`)**: thay ngẫu nhiên 5% token thật thành `UNK` để buộc mô hình không quá lệ thuộc vào ID từ, học tốt hơn từ ngữ cảnh và ký tự (chống overfit, cải thiện OOV).
  2. `chars` → **Char-CNN** (`char_dim=30`, `char_filters=50`, hoặc tùy chọn `CharBiLSTM`): trích xuất đặc trưng hình thái ở mức ký tự bên trong từng từ (chữ hoa, chữ số trong `BN123`, dấu gạch chéo trong ngày `15/3`, tiền tố/hậu tố) — đặc biệt hữu ích khi gặp từ `UNK`/OOV.
  3. Ghép (`concat`) vector từ (300d) + vector ký tự (50d) = 350d → `Dropout (0.33)`.
  4. Đưa qua **BiLSTM 2 lớp** (`hidden=256` mỗi chiều → đầu ra `512d`), dùng `pack_padded_sequence` / `pad_packed_sequence` để LSTM không tính toán trên các bước `PAD`.
  5. `Dropout` → tầng `Linear (512 -> num_tags)` tạo ma trận điểm thế vị trí **`emissions` `[B, T, K]`**.
  6. Đưa `emissions` vào tầng **CRF** để tính NLL loss khi train hoặc giải mã **Viterbi** khi predict.

---

### Câu 5
> Tầng **Linear-Chain CRF** (`crf.py`) giải quyết nhược điểm gì của Softmax/Argmax độc lập? Giải thích ngắn gọn cách nhóm bạn cài đặt:
> 1. Điểm số $s(X, y)$ của một chuỗi nhãn.
> 2. Hàm mất mát NLL $\log Z(X) - s(X, y^*)$ và tại sao thuật toán Forward phải tính trong **log-space (`logsumexp`)**.
> 3. Thuật toán **Viterbi** khi inference và cơ chế **`constrain_bio`**.

**Ý chính cần trả lời:**
- **Nhược điểm của Softmax/Argmax độc lập:** Chọn nhãn tốt nhất cho từng token một cách riêng rẽ, không xét sự phụ thuộc giữa nhãn đứng trước và đứng sau → dễ sinh chuỗi vô lý theo BIO (ví dụ `O -> I-LOCATION`, hoặc `B-NAME -> I-LOCATION`).
- **Điểm số chuỗi nhãn $s(X, y)$:**
  $$s(X, y) = \text{start}[y_0] + \sum_{t=0}^{T-1} E_{t, y_t} + \sum_{t=1}^{T-1} T[y_{t-1}, y_t] + \text{end}[y_{T-1}]$$
  gồm điểm bắt đầu, tổng điểm `emissions`, tổng điểm chuyển trạng thái `transitions[i, j]` và điểm kết thúc (chỉ tính trên vị trí `mask=True`).
- **NLL Loss & Forward trong log-space:**
  - $\text{NLL} = \log Z(X) - s(X, y^*) \ge 0$, với $Z(X) = \sum_{\tilde{y}} e^{s(X, \tilde{y})}$ là tổng phân hoạch trên toàn bộ $K^T$ chuỗi nhãn khả dĩ.
  - Không thể duyệt hết $K^T$ chuỗi nên dùng **quy hoạch động Forward** (độ phức tạp $O(T \cdot K^2)$). Phải tính trong **log-space bằng `torch.logsumexp`** để tránh tràn số trên/dưới (*numerical overflow/underflow*) khi lấy hàm mũ $e^{s}$.
- **Viterbi & `constrain_bio`:**
  - **Viterbi:** Thay `logsumexp` bằng `max` và lưu vết `best_prev` ở mỗi bước, sau đó truy ngược (backtrack) từ vị trí token thật cuối cùng để tìm chuỗi $y^*$ có tổng điểm lớn nhất toàn cục.
  - **`constrain_bio`:** Cộng phạt cứng (`penalty = -1e4`) vào `start_constraints` (cấm bắt đầu bằng `I-*`) và `trans_constraints` (cấm `O -> I-X` hoặc `B/I-Y -> I-X` khi $Y \neq X$). (Trong `bilstm_crf.yaml` mặc định `constrain_bio=false` để ma trận `transitions` tự học từ dữ liệu).

---

### Câu 6
> Mô tả ngắn gọn quy trình huấn luyện `BiLSTM-CRF` (`scripts/train_bilstm.py`): dùng optimizer gì, xử lý bùng nổ gradient thế nào, tiêu chí chọn checkpoint và dừng sớm (early stopping) là gì?

**Ý chính cần trả lời:**
- Đọc YAML config và CoNLL → xây vocab chỉ từ `train` → tạo `DataLoader` (`batch_size=32`, `seed=42`).
- Vòng lặp huấn luyện: `optimizer.zero_grad()` → tính `loss` (CRF NLL) → `loss.backward()` → **gradient clipping (`clip=5.0`)** để chống bùng nổ gradient đặc trưng của RNN/LSTM → cập nhật bằng **Adam (`lr=1e-3`)**.
- Cuối mỗi epoch, đánh giá trên tập **Dev** bằng **Strict Span-level F1 (`seqeval`, IOB2)**.
- Lưu `best.pt` khi Dev F1 cải thiện; áp dụng **Early Stopping (`patience=7`)** nếu Dev F1 không tăng sau 7 epoch liên tiếp (tối đa 50 epochs).

---

## Phần 4 — Nhánh 2: Pretrained Transformers (`src/models/pretrained/transformer_ner.py`)

### Câu 7
> Khi dùng Pretrained Transformer (như PhoBERT, XLM-RoBERTa) cho NER, một từ gốc có thể bị tách thành nhiều **subword**. Nhóm bạn xử lý sự lệch độ dài giữa **word** và **subword** như thế nào (`token_alignment.py` và `transformer_ner.py`)?

**Ý chính cần trả lời:**
- **Vấn đề:** Bộ tokenizer BPE/SentencePiece tách 1 từ gốc thành $m \ge 1$ subword (ví dụ `"COVID-19"` → nhiều mảnh), kèm token đặc biệt `<s>` (`bos`) và `</s>` (`eos`), làm chiều dài chuỗi subword dài hơn số nhãn word-level.
- **Giải pháp `First-Subword Gather` của nhóm:**
  1. Trong `align_tokens_and_tags` (`src/data_loader/token_alignment.py`): mã hóa từng từ gốc, ghi lại chỉ số vị trí **subword đầu tiên** của mỗi từ vào `first_subword_indices`; các subword phía sau và token đặc biệt nhận nhãn `IGNORE_INDEX = -100`. Giới hạn độ dài `max_seq_len = 256`.
  2. Trong `TransformerNER._word_emissions`: đưa chuỗi subword qua `backbone` → `Dropout` → `Linear classifier` ra logits mức subword, sau đó dùng **`sub_logits.gather(1, gather_idx)`** theo `first_subword_idx` để rút đúng vector logits đại diện cho từng **từ gốc** (`word_emissions`).
  3. Nhờ quy về mức từ gốc trước khi vào head, cả **Linear Cross-Entropy** lẫn **Linear-Chain CRF** đều chạy thống nhất trên chuỗi nhãn cấp từ với cùng `mask`.

---

### Câu 8
> So sánh **PhoBERT** và **XLM-RoBERTa** trong thực nghiệm của nhóm:
> 1. Tại sao PhoBERT chạy ở `word-level` (134.4M tham số) lại đạt F1 cao hơn và nhanh hơn XLM-R (`syllable-level`, 277.5M tham số)?
> 2. Tác động của **CRF head vs. Linear head**, và **Fine-tuning toàn bộ vs. Frozen backbone** trong các thực nghiệm ablation là gì?
> 3. Tại sao khi fine-tune PhoBERT (`configs/phobert.yaml`) lại dùng 2 learning rate khác nhau (`lr=3e-5` cho backbone và `head_lr=1e-3` cho head) kèm `warmup_ratio=0.1` và `grad_accum_steps=2`?

**Ý chính cần trả lời:**
1. **PhoBERT vs. XLM-RoBERTa:**
   - **PhoBERT (`vinai/phobert-base-v2`, word + CRF):** Test F1 **95.93%**, Macro F1 **94.56%**, OOV **92.54%**, Latency **8.20 ms/câu**. Thắng vì được pretrain chuyên sâu trên ngữ liệu tiếng Việt lớn ở đúng mức từ ghép (`word-level`), bộ từ vựng tập trung cho tiếng Việt nên ít bị băm nhỏ subword và ít tham số hơn (~134M).
   - **XLM-R (`xlm-roberta-base`, syllable + CRF):** Test F1 **95.51%**, Latency **11.33 ms/câu** (~277M tham số vì bảng từ vựng đa ngôn ngữ 250k token rất lớn). Khi chạy XLM-R ở `word-level`, F1 còn giảm xuống **94.84%** vì XLM-R không được pretrain với ký tự nối từ `_`.
2. **Ablation Head & Frozen:**
   - **CRF vs. Linear:** Thêm CRF giúp cải thiện ổn định nhưng mức tăng không quá lớn như ở BiLSTM vì Transformer đã nắm ngữ cảnh rất mạnh (`PhoBERT`: 95.53% → **95.93%**; `XLM-R syllable`: 95.14% → **95.51%**).
   - **Frozen vs. Fine-tune:** Đóng băng backbone (`phobert_word_frozen`) làm Test F1 tụt mạnh từ **95.93%** xuống **86.37%** (OOV tụt từ 92.54% xuống 79.78%, riêng nhãn `JOB` còn 43.14% và `ORGANIZATION` 55.65%). Chứng tỏ bắt buộc phải fine-tune backbone để thích nghi với miền y tế COVID-19.
3. **Differential LR, Warmup & Gradient Accumulation:**
   - Backbone đã học sẵn biểu diễn ngôn ngữ tốt nên cần `lr` nhỏ (`3e-5`) để tránh phá vỡ tri thức cũ (*catastrophic forgetting*), còn tầng `classifier`/CRF khởi tạo ngẫu nhiên nên cần `head_lr` lớn hơn (`1e-3`) để hội tụ kịp.
   - `warmup_ratio=0.1`: tăng LR tuyến tính ở 10% bước đầu giúp ổn định gradient khi mới khởi tạo head.
   - `grad_accum_steps=2` với `batch_size=16` tạo kích thước batch hiệu dụng là **32** mà không tốn gấp đôi VRAM GPU.

---

## Phần 5 — Nhánh 3: LLM In-Context Learning (`src/models/llm_experiments/`)

### Câu 9
> Pipeline đánh giá **LLM (Gemini 3.5 Flash Lite)** hoạt động như thế nào? Tại sao không bảo LLM xuất thẳng chuỗi nhãn BIO mà lại yêu cầu xuất **JSON** rồi dùng parser chuyển sang IOB2?

**Ý chính cần trả lời:**
- **Pipeline (`run_llm_eval.py` & `parser.py`):**
  1. Dựng prompt theo chế độ **Zero-shot** (mô tả 10 loại thực thể + luật) hoặc **Few-shot** (thêm các ví dụ minh họa đầu vào/đầu ra JSON).
  2. Gửi câu theo lô (`--batch_size 10`, hỗ trợ `--resume` lưu checkpoint từng phần để tránh mất dữ liệu khi lỗi mạng/rate limit).
  3. Dùng `parser.py` (`extract_json_from_text`, `parse_llm_response_to_bio`) để bóc khối JSON (xử lý markdown ```` ```json ````, văn bản giải thích thừa, lỗi phẩy thừa), chuẩn hóa Unicode NFC và ánh xạ từng cặp `{text, label}` ngược lại dãy token gốc thành chuỗi nhãn **IOB2**.
- **Tại sao dùng JSON thay vì xuất trực tiếp BIO?**
  - LLM rất dễ bị lệch số lượng token (thêm/bớt/gộp từ) khi phải gán nhãn 1-1 cho từng token trong câu dài.
  - Xuất JSON dạng danh sách thực thể rút trích ngắn gọn hơn (tốn ít output token, giảm chi phí & độ trễ) và dễ kiểm soát/hậu xử lý bằng parser để đảm bảo đầu ra luôn hợp lệ chuẩn IOB2 khi đưa vào `seqeval`.

---

### Câu 10
> Dựa trên kết quả và phân tích lỗi (`error_analysis.py`), **LLM Few-shot / Zero-shot** có điểm mạnh và điểm yếu gì nổi bật so với BiLSTM-CRF và PhoBERT?

**Ý chính cần trả lời:**
- **Điểm mạnh:**
  - **Không cần huấn luyện lại (zero/few-shot)** — triển khai nhanh khi chưa có dữ liệu gán nhãn lớn.
  - **Khả năng tổng quát hóa OOV vượt BiLSTM-CRF:** `Gemini 3.5 Flash Lite Few-shot` đạt **OOV F1 = 87.56%** (Zero-shot **86.90%**), cao hơn hẳn BiLSTM-CRF (**80.83%**) nhờ tri thức nền khổng lồ đã được pretrain.
- **Điểm yếu:**
  - **Test F1 tổng thể thấp hơn mô hình supervised:** Few-shot đạt **89.55%**, Zero-shot **88.91%** (thấp hơn PhoBERT ~6.4% và BiLSTM-CRF ~3.1%).
  - **Các nhóm lỗi phổ biến:**
    - **Lỗi ranh giới (Boundary error):** Cắt thừa/thiếu danh từ chung đứng trước thực thể (ví dụ `"Bệnh viện Bạch Mai"` vs. `"Bạch Mai"`, hoặc `"ngày 15/3"` vs. `"15/3"`), do quy ước gán nhãn đặc thù của `PhoNER_COVID19` khác với trực giác chung của LLM.
    - **Lỗi nhầm loại (Type confusion):** Nhầm giữa `LOCATION` và `ORGANIZATION` (ví dụ tên bệnh viện/trường học/công ty).
    - **Lỗi bỏ sót (FN) / sinh thừa (FP)** ở các lớp mơ hồ như `JOB` (58.93%), `ORGANIZATION` (77.31%).
  - **Độ trễ rất cao & phụ thuộc API:** **415.65 ms/câu** (Few-shot, batch 10) đến **803.51 ms/câu** (Zero-shot) — chậm hơn PhoBERT ~50–100 lần và chậm hơn BiLSTM-CRF ~130–250 lần.

---

## Phần 6 — Đánh giá, Kết quả thực nghiệm & Hệ thống Demo

### Câu 11
> Nguyên tắc đánh giá độ chính xác của bài toán NER trong dự án là gì? *(Chi tiết 5 nguyên tắc từ `metrics.py` và `analyze_oov.py`)*

**5 nguyên tắc cốt lõi:**
1. **Strict Span-level F1 (`seqeval`, `mode="strict"`, `scheme=IOB2`):** Không dùng Token Accuracy vì đa số token là `O`. Một thực thể chỉ là **TP** khi khớp tuyệt đối cả `start`, `end`, `tag` và đúng luật IOB2.
2. **Công thức cấp độ Span:** $\text{Precision} = \frac{TP}{TP + FP}$, $\text{Recall} = \frac{TP}{TP + FN}$, $F_1 = \frac{2PR}{P + R}$.
3. **Kết hợp Micro F1 & Macro F1:** Micro F1 đo hiệu năng tổng trên 11.735 thực thể; Macro F1 lấy trung bình 10 lớp để không che giấu các lớp hiếm/khó.
4. **Phân tách In-Vocab F1 & OOV F1:** Span là OOV nếu có ít nhất 1 token (đã lowercase) chưa từng xuất hiện trong `train`.
5. **Tách tập nghiêm ngặt & đo Latency:** Chọn checkpoint/siêu tham số chỉ trên **Dev**; chấm điểm cuối một lần trên **Test**; đo thêm **Latency (ms/câu)**.

---

### Câu 12
> Nhìn vào bảng kết quả thực nghiệm trên 3.000 câu Test (`outputs/comparison_table.md`):
> 1. Tại sao nhãn **`JOB`** luôn có F1 thấp nhất trên **tất cả** các mô hình (PhoBERT ~79.7%, BiLSTM 65.1%, LLM 58.9%), trong khi `DATE`, `PATIENT_ID`, `AGE` lại đạt 96–99%?
> 2. Nếu phải chọn mô hình để triển khai vào một hệ thống thực tế, bạn chọn mô hình nào trong các tình huống khác nhau?
> 3. Web Demo Streamlit (`app/app.py`) và bộ kiểm thử đơn vị (`tests/`) đóng vai trò gì trong dự án?

**Ý chính cần trả lời:**
1. **Tại sao `JOB` thấp nhất còn `DATE` / `PATIENT_ID` / `AGE` rất cao?**
   - `JOB` vừa **ít mẫu nhất** trong dữ liệu (chỉ 205 mẫu train, 173 mẫu test), vừa có **biểu đạt đa dạng, ranh giới dài và mơ hồ** (ví dụ `"nhân viên phục vụ tại quán bar"`, `"bác sĩ khoa hồi sức"` — dễ bị cắt thiếu hoặc nhầm với cụm danh từ thường/tổ chức).
   - Ngược lại, `DATE` (2.549 train), `PATIENT_ID` (3.240 train), `AGE` (682 train) có **mẫu hình cú pháp cố định, dễ nhận diện** (số, định dạng `dd/mm`, từ khóa `"BN"`, `"bệnh nhân"`, `"tuổi"`).
2. **Lựa chọn mô hình theo bài toán thực tế (Trade-off):**
   - **Cần độ chính xác cao nhất, triển khai production tiếng Việt:** Chọn **PhoBERT (Word + CRF)** — Test F1 **95.93%**, OOV **92.54%**, tốc độ tốt (**8.20 ms/câu**).
   - **Văn bản chưa có bộ tách từ chuẩn hoặc đa ngôn ngữ:** Chọn **XLM-RoBERTa (Syllable + CRF)** — Test F1 **95.51%**, không phụ thuộc word segmenter.
   - **Thiết bị cấu hình yếu / không có GPU / cần cực nhanh & nhẹ:** Chọn **BiLSTM-CRF** — nhanh nhất (**3.11 ms/câu**), chấp nhận giảm OOV F1 (80.83%).
   - **Chưa có dữ liệu gán nhãn (miền mới hoàn toàn) / làm prototype nhanh hoặc gán nhãn tự động ban đầu:** Dùng **LLM Few-shot** (OOV 87.56%), chấp nhận độ trễ cao và chi phí API.
3. **Web Demo Streamlit & Unit Tests:**
   - **Web Demo (`app/app.py`):** Cho phép nhập câu bất kỳ hoặc chọn câu mẫu, chạy **song song cả 3 trường phái** (BiLSTM-CRF, PhoBERT/XLM-R, LLM), tô màu trực quan từng span thực thể theo loại nhãn và so sánh trực tiếp lỗi giữa các mô hình.
   - **Unit Tests (`tests/`, chạy bằng `pytest`):** Kiểm tra tự động tính đúng đắn của các thành phần nhạy cảm: đọc CoNLL & chuyển IOB1→IOB2, Char-CNN/BiLSTM, công thức CRF Forward/Viterbi & BIO constraints, `TransformerNER` alignment, LLM parser JSON→IOB2 và `error_analysis`.

---

## Bảng số liệu nhanh để nhớ khi bảo vệ (3.000 câu Test, Strict IOB2)

| Mô hình | Cấp độ | Dev F1 | Test F1 | Macro F1 | In-Vocab F1 | OOV F1 | Latency (ms/câu) |
|---|---|---:|---:|---:|---:|---:|---:|
| **PhoBERT + CRF** (`phobert_word_crf_best`) | Word | 96.30% | **95.93%** | **94.56%** | **96.39%** | **92.54%** | 8.20 |
| **XLM-R + CRF** (`xlmr_syllable_crf`) | Syllable | 95.93% | 95.51% | 93.96% | 95.79% | 91.94% | 11.33 |
| **XLM-R + Linear** (`xlmr_syllable_linear`) | Syllable | 95.81% | 95.14% | 93.59% | 95.36% | 92.44% | 10.31 |
| **BiLSTM-CRF** (`bilstm_dropout_05`) | Word | 93.20% | 92.63% | 89.32% | 94.13% | 80.83% | **3.11** |
| **Gemini 3.5 Flash Lite Few-shot** | Word | — | 89.55% | 86.05% | 89.81% | 87.56% | 415.65 |
| **Gemini 3.5 Flash Lite Zero-shot** | Word | — | 88.91% | 86.05% | 89.17% | 86.90% | 803.51 |
| *PhoBERT Frozen (ablation)* | Word | 86.49% | 86.37% | 81.91% | 87.17% | 79.78% | 7.14 |
