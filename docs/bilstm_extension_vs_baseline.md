# Extension BiLSTM-CRF vs. Mô hình Baseline Tự Thiết Kế (PhoNER_COVID19)

Tài liệu này mô tả **gói mở rộng (Extension)** cho nhánh **BiLSTM-CRF tự cài đặt từ đầu** (`4.24M` tham số), được xây dựng trực tiếp từ những bài học chẩn đoán lỗi trên mô hình baseline (`bilstm_dropout_05`). Mục tiêu là **đối chiếu có kiểm soát từng thay đổi so với baseline** để kiểm chứng tác động thực tế lên **Macro F1**, **`JOB` F1**, và **OOV F1** mà không đánh đổi tốc độ suy luận hay làm tụt **Micro F1**.

---

## 1. Những gì rút ra từ mô hình Baseline (`bilstm_dropout_05`)

Trên tập kiểm thử `PhoNER_COVID19` (3.000 câu, 11.735 thực thể, Strict IOB2):

| Chỉ số | Baseline BiLSTM-CRF (`bilstm_dropout_05`) | Mốc tham chiếu PhoBERT-CRF | Khoảng cách & Chẩn đoán |
|---|---:|---:|---|
| **Test Micro F1** | `92.63%` (P `93.05%` / R `92.20%`) | `95.93%` | Thấp hơn `3.30%`, Precision cao hơn Recall |
| **Test Macro F1** | `89.32%` | `94.56%` | Thấp hơn `5.24%` — bị kéo tụt bởi các lớp hiếm |
| **In-Vocab F1** | `94.13%` | `96.39%` | Khá sát Transformer khi từ đã xuất hiện trong `train` |
| **OOV F1** | **`80.83%`** | `92.54%` | **Điểm nghẽn #1 (`-11.71%`):** Word Embedding khởi tạo ngẫu nhiên không biết ngữ nghĩa từ mới |
| **`JOB` F1** | **`65.06%`** (173 mẫu test) | `79.66%` | **Điểm nghẽn #2 (`-14.60%`):** Chỉ 205 mẫu train, cụm nghề nghiệp dài & đa dạng |
| **Latency** | **`3.11 ms/câu`** | `8.20 ms/câu` | **Lợi thế cốt lõi:** Nhanh gấp `2.6×`, nhẹ hơn `31×` về tham số |

### 3 bài học cốt lõi dẫn tới thiết kế Extension
1. **Khởi tạo ngẫu nhiên gây "mù ngữ nghĩa" với từ OOV:** Baseline khởi tạo `Word Embedding 300d` từ phân phối đều $U(-\sqrt{3/d}, +\sqrt{3/d})$. Dù đã có `Char-CNN (k=3)` và `word_dropout=0.05`, mô hình vẫn tụt từ `94.13%` (In-Vocab) xuống `80.83%` (OOV) khi gặp tên riêng, địa danh, nghề nghiệp chưa thấy trong `train`.
2. **Mất cân bằng dữ liệu cực mạnh đè bẹp lớp thiểu số:** `LOCATION` có 5.398 mẫu train trong khi `JOB` chỉ có 205 mẫu và `TRANSPORTATION` có 226 mẫu → gradient bị chi phối bởi lớp đông, khiến mô hình bảo thủ và bỏ sót (`Recall` thấp) trên `JOB`.
3. **Tầng giải mã & đặc trưng ký tự còn dư địa cải thiện không tốn tham số:** Baseline đang để `constrain_bio=False`, dùng 1 kích thước kernel duy nhất (`k=3`) cho `Char-CNN`, và chưa tận dụng đặc trưng hình thái / từ điển tiền tố nghề nghiệp dù tiếng Việt có tín hiệu hình thái rất rõ (chữ hoa, số, dấu `_`, tiền tố *bác_sĩ, nhân_viên, công_nhân...*).

---

## 2. Bản vẽ Kiến trúc Mô hình (Baseline & Extension)

### 2.1. Kiến trúc tổng quan Baseline (Nhánh 1 BiLSTM-CRF & Nhánh 2 TransformerNER)

![Kiến trúc Baseline BiLSTM-CRF và TransformerNER](report/figures/fig_architecture.png)

### 2.2. Kiến trúc Extension BiLSTM-CRF (Pha 1 — đối chiếu các khối nâng cấp)

Các khối có nhãn **`[MỚI / NÂNG CẤP]`** là điểm thay đổi so với baseline `bilstm_dropout_05`; khối backbone BiLSTM `2×256` được giữ nguyên để cô lập tác động và bảo toàn độ trễ `~3.1 ms/câu`.

```mermaid
flowchart TD
    DATA["Dữ liệu huấn luyện PhoNER_COVID19 (word-level)<br/>[MỚI] Oversampling 2x / Contextual Entity Replacement 2x<br/>(pool từ train + lexicon ~50 cụm nghề nghiệp)"]

    DATA --> W_IN["Từ đầu vào [B, T]<br/>(Word Dropout 0.05)"]
    DATA --> C_IN["Ký tự [B, T, L] (L <= 40)<br/>(giữ hoa/thường)"]
    DATA --> O_IN["[MỚI] Đặc trưng hình thái & từ điển<br/>(5-bit: is_title, is_upper, has_digit,<br/>has_underscore, in_job_lexicon)"]

    W_IN --> W_EMB["[NÂNG CẤP] Word Embedding [B, T, 300]<br/>Pre-trained PhoW2V word_300d (freeze=False)"]
    C_IN --> C_ENC["[NÂNG CẤP] Multi-scale Char-CNN<br/>k in {2, 3, 4} song song -> MaxPool [B, T, 75]"]
    O_IN --> O_VEC["[MỚI] Orthographic / Gazetteer<br/>Binary Vector [B, T, 5]"]

    W_EMB --> CONCAT["Ghép vector (Concat) + Dropout (0.5)<br/>[B, T, 380] (Baseline: [B, T, 350])"]
    C_ENC --> CONCAT
    O_VEC --> CONCAT

    CONCAT --> LSTM["Backbone BiLSTM 2 lớp (GIỮ NGUYÊN)<br/>256/chiều + pack_padded_sequence -> [B, T, 512]"]
    LSTM --> FC["Dropout (0.5) + Linear (512 -> 20)<br/>Điểm phát xạ emissions [B, T, 20]"]

    FC --> BIAS["[MỚI] Logit Bias Tuning (chỉ lúc giải mã)<br/>+ Delta_b cho B-JOB / I-JOB (tune trên Dev)"]
    BIAS --> CRF["[NÂNG CẤP] Linear-Chain CRF<br/>constrain_bio=True (phạt -1e4 chuyển tiếp IOB2 sai)<br/>Train: NLL (LogSumExp) | Predict: Viterbi"]
    CRF --> OUT["Chuỗi nhãn IOB2 hợp lệ -> Span thực thể"]
```

---

## 3. So sánh chi tiết: Baseline vs. Extension (Pha 1 — BiLSTM-CRF)

Mọi thành phần mới đều được bật/tắt qua cờ YAML (mặc định `false`) để **tương thích ngược 100%** với các checkpoint baseline và bộ `pytest` hiện có.

| Thành phần | Mô hình Baseline (`bilstm_dropout_05`) | Mô hình Extension (Pha 1) | Bài học / Lý do thay đổi |
|---|---|---|---|
| **1. Tầng giải mã CRF** | `use_crf=True`, **`constrain_bio=False`**, không chỉnh bias đầu ra | Bật **`constrain_bio=True`** (phạt $-10^4$ chuyển tiếp IOB2 sai) + **Logit Bias Tuning** ($\Delta b$ cho `B-JOB`/`I-JOB`, tune trên **Dev**) | Loại bỏ hoàn toàn lỗi đứt gãy chuỗi `O -> I-X` / `B-Y -> I-X`; cân bằng P/R cho lớp hiếm `JOB` mà không đổi cấu trúc mạng |
| **2. Word Embedding (300d)** | Khởi tạo ngẫu nhiên $U(-\sqrt{3/d}, +\sqrt{3/d})$ (`embedding.path: null`) | Nạp **Pre-trained PhoW2V `word_300d`**, `freeze: false` (tải tự động vào `data/embeddings/`, log `inspect_coverage`) | Đưa sẵn quan hệ ngữ nghĩa tiếng Việt (như *bác_sĩ, y_tá, điều_dưỡng*) vào không gian 300d → đánh thẳng vào điểm nghẽn OOV (`80.83%`) |
| **3. Dữ liệu huấn luyện** | Dùng nguyên tập `train` gốc (5.027 câu; `JOB` = 205, `TRANSPORTATION` = 226) | **(a) Weighted Oversampling (`2×`)** cho câu chứa nhãn hiếm; **(b) Contextual Entity Replacement (`2×`)** từ pool `train` + từ điển ~50 cụm nghề nghiệp `word-level` | Tăng tần suất cập nhật gradient và đa dạng cụm từ cho lớp hiếm mà không gây rò rỉ dữ liệu từ `dev`/`test`, giới hạn `2×` để tránh overfit khung câu |
| **4. Char Encoder** | `Char-CNN` đơn cửa sổ `k=3` (`50` filters) | **Multi-scale Char-CNN** song song $k \in \{2, 3, 4\}$ (giữ tổng số filter gọn ~`60–75`) | Bắt đồng thời cụm 2, 3, 4 ký tự đặc trưng tiếng Việt, mã bệnh nhân (`BNxxx`), ngày tháng và thuật ngữ y tế |
| **5. Đặc trưng hình thái & Từ điển** | Không có (`word_vocab` lowercase, chỉ có `char_vocab` giữ hoa/thường) | Ghép thêm **vector nhị phân 5-bit** (`is_title`, `is_upper`, `has_digit`, `has_underscore`, `in_job_lexicon`) trước tầng BiLSTM | Cung cấp tín hiệu tường minh cho tên riêng, mã định danh và tiền tố nghề nghiệp mà chỉ tốn rất ít tham số |
| **6. Backbone BiLSTM** | 2 lớp, `hidden=256` (2 chiều = `512`), `dropout=0.5`, `word_dropout=0.05` | **Giữ nguyên** (`2×256`, `dropout=0.5`, `word_dropout=0.05`, `Adam lr=1e-3`, `clip=5.0`, `seed=42`) | Cô lập đúng tác động của từng thay đổi Extension, giữ nguyên tốc độ suy luận ~`3.1 ms/câu` |

---

## 4. Nguyên tắc Thực nghiệm & Tiêu chí Chấp nhận (Ablation Hygiene)

1. **Giữ nguyên Baseline sạch:** Không sửa số liệu hay dữ liệu của bảng baseline gốc trong báo cáo; toàn bộ Extension được báo cáo thành **nhóm thực nghiệm mở rộng riêng biệt**.
2. **Ablation độc lập trên cùng `seed=42`:** Chạy lần lượt từng thay đổi đơn lẻ trên nền `bilstm_dropout_05` để đo chính xác đóng góp của từng kỹ thuật, sau đó mới gộp các kỹ thuật đạt tiêu chí thành phiên bản `BiLSTM-CRF Extension (Combined)`.
3. **Không rò rỉ tập Test:** Mọi siêu tham số, hệ số nhân bản `2×`, và hệ số Logit Bias $\Delta b$ chỉ được chọn trên **tập Dev** (2.000 câu); **tập Test** (3.000 câu) chỉ chấm điểm một lần cuối.
4. **Tiêu chí chấp nhận một nâng cấp là "thành công":**
   - Cải thiện **Macro F1** (đặc biệt **`JOB` F1**) và/hoặc **OOV F1** trên tập Dev.
   - Ràng buộc cứng: **không làm tụt Micro F1** trên Dev (mức giảm tối đa cho phép $\le 0.10\%$).
5. **Tính tái lập:** Nguồn bổ sung (PhoW2V `word_300d`, từ điển nghề nghiệp ~50 cụm) đều tải/quản lý tự động bằng script trong repo, không dùng gán nhãn tay hay gọi API LLM để sinh dữ liệu huấn luyện.

---

## 5. Lộ trình Triển khai & Bảng Theo Dõi Kết Quả (Trước / Sau)

### Pha 1 — Extension BiLSTM-CRF (Ưu tiên triển khai ngay)

| Mã TN | Biến thể | Thay đổi so với Baseline | Dev F1 | Test Micro F1 | Test Macro F1 | OOV F1 | `JOB` F1 | Latency (ms) | Trạng thái |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `B0` | **Baseline (`bilstm_dropout_05`)** | Mô hình gốc tự thiết kế | `93.20%` | `92.63%` | `89.32%` | `80.83%` | `65.06%` | `3.11` | Đã có |
| `E1` | `+ CRF Bio & Logit Bias` | `constrain_bio=True` + tune $\Delta b$ trên Dev | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Sắp chạy |
| `E2` | `+ PhoW2V 300d` | Nạp `PhoW2V word_300d` (`freeze=false`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Sắp chạy |
| `E3a` | `+ Oversampling (2×)` | Nhân bản có trọng số câu chứa lớp hiếm | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Sắp chạy |
| `E3b` | `+ Entity Replacement (2×)` | Thay thế thực thể từ pool `train` + lexicon ~50 cụm | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Sắp chạy |
| `E4` | `+ Multi-scale Char + Orth/Gaz` | Char-CNN $k\in\{2,3,4\}$ + 5-bit Orthographic/Gazetteer | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Sắp chạy |
| `E*` | **Extension Combined** | Gộp các kỹ thuật đạt tiêu chí ở `E1–E4` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Sắp chạy |

### Pha 2 — Hướng mở rộng tương lai (khi có checkpoint & GPU Transformer)
- **Knowledge Distillation (`PhoBERT-CRF` → `BiLSTM-CRF`):** Chưng cất ma trận phát xạ mềm bằng hàm mất mát kết hợp $\alpha \mathcal{L}_{\text{CRF}} + (1 - \alpha)\mathcal{L}_{\text{KL}}$ để giữ độ trễ `~3.1 ms` nhưng hưởng ngữ cảnh sâu của Transformer.
- **Cross-Sentence Context (PhoBERT / XLM-R):** Ghép thêm câu trước làm ngữ cảnh liên câu để giải quyết các ca tách chủ thể định danh bệnh nhân sang hai câu khác nhau.
- **Model Ensembling:** Tổ hợp điểm phát xạ chuẩn hóa của `PhoBERT-CRF` + `XLM-R-CRF` + `BiLSTM-CRF Extension` trước khi chạy Viterbi cuối.
