# Tóm Tắt: Bài Toán (Input/Output), Bộ Dữ Liệu PhoNER_COVID19 và Nhánh LLM

Tài liệu tổng hợp ngắn gọn, có hệ thống về **đầu vào/đầu ra bài toán**, **bộ dữ liệu PhoNER_COVID19** và **nhánh mô hình ngôn ngữ lớn (LLM In-Context Learning)** trong dự án **VietnameseNER**.

---

## 1. Phát Biểu Bài Toán & Input / Output

### 1.1. Mục tiêu
Nhận dạng thực thể có tên (**Named Entity Recognition — NER**) là bài toán gán nhãn chuỗi nhằm **xác định ranh giới (span)** và **phân loại** các thực thể quan trọng (mã bệnh nhân, địa điểm, triệu chứng, ngày tháng, tổ chức, v.v.) trong văn bản dịch tễ tiếng Việt.

### 1.2. Đầu vào (Input)
- **Dạng tổng quát:** Một câu văn bản tiếng Việt đã chuẩn hóa Unicode **NFC**, được tách thành chuỗi $T$ đơn vị $X = (x_1, x_2, \dots, x_T)$.
- **Hai cấp độ biểu diễn:**
  - **Mức từ (`word`):** Các âm tiết trong từ ghép được nối bằng dấu gạch dưới `_` (VD: `Bệnh_nhân`, `điều_trị`, `Bệnh_viện`). Phù hợp với PhoBERT, BiLSTM-CRF và đánh giá LLM.
  - **Mức âm tiết (`syllable`):** Giữ nguyên từng âm tiết rời theo khoảng trắng (VD: `Bệnh`, `nhân`, `điều`, `trị`). Phù hợp với XLM-RoBERTa (SentencePiece) để tránh lỗi lan truyền từ công cụ tách từ.

### 1.3. Đầu ra (Output)
- **Chuỗi nhãn IOB2 chuẩn:** $Y = (y_1, y_2, \dots, y_T)$ có độ dài bằng đúng số token đầu vào ($|Y| = |X| = T$), với quy ước:
  - `B-<TYPE>`: Token bắt đầu của thực thể thuộc loại `<TYPE>`.
  - `I-<TYPE>`: Token tiếp theo bên trong thực thể thuộc loại `<TYPE>`.
  - `O`: Token không thuộc thực thể nào.
- **Không gian nhãn:** 10 loại thực thể $\Rightarrow$ tối đa **21 nhãn** (10 `B-*` + 10 `I-*` + `O`). Thực tế nhãn `I-GENDER` không xuất hiện trong tập dữ liệu (giới tính chỉ gồm 1 token `nam`/`nữ`), nên từ điển nhãn train từ đầu của BiLSTM-CRF gồm **20 nhãn**, còn `TransformerNER` giữ chuẩn **21 nhãn**.
- **Đầu ra trung gian của nhánh LLM:** Mảng JSON chứa các đối tượng `{"entity": "...", "label": "...", "context": "..."}` (sau đó được `parser.py` ánh xạ ngược về chuỗi nhãn IOB2 khớp chính xác token gốc để chấm điểm công bằng).

### 1.4. Ví dụ minh họa Input → Output

**Câu đầu vào (mức từ):**
> `Bệnh_nhân 91 đang điều_trị tại Bệnh_viện Chợ_Rẫy ở TP.HCM từ ngày 18/03/2020 .`

**Ánh xạ Token → Nhãn IOB2:**

| Token ($x_t$) | `Bệnh_nhân` | `91` | `đang` | `điều_trị` | `tại` | `Bệnh_viện` | `Chợ_Rẫy` | `ở` | `TP.HCM` | `từ` | `ngày` | `18/03/2020` | `.` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Nhãn ($y_t$)** | `O` | `B-PATIENT_ID` | `O` | `O` | `O` | `B-LOCATION` | `I-LOCATION` | `O` | `B-LOCATION` | `O` | `O` | `B-DATE` | `O` |

**Đầu ra JSON tương ứng của LLM:**
```json
[
  {"entity": "91", "label": "PATIENT_ID", "context": "Bệnh nhân 91"},
  {"entity": "Bệnh viện Chợ Rẫy", "label": "LOCATION"},
  {"entity": "TP.HCM", "label": "LOCATION"},
  {"entity": "18/03/2020", "label": "DATE"}
]
```

### 1.5. Quy chuẩn đánh giá
- Sử dụng **Strict Span-level F1** (`seqeval`, chuẩn IOB2): một thực thể dự đoán chỉ được tính là đúng (**Exact Match / TP**) khi khớp **đồng thời cả ranh giới (start–end) lẫn loại nhãn**.
- Đánh giá tách riêng **In-Vocab F1** và **OOV F1** (một entity span được xếp vào nhóm **OOV** nếu chứa **ít nhất 1 token** viết thường chưa từng xuất hiện trong tập Train).

---

## 2. Bộ Dữ Liệu (Dataset: PhoNER_COVID19)

### 2.1. Tổng quan & Nguồn dữ liệu
- **Tên bộ dữ liệu:** `PhoNER_COVID19` (VinAI Research, Truong et al., 2021).
- **Miền dữ liệu:** Các bản tin báo chí về tình hình dịch tễ COVID-19 tại Việt Nam, có mật độ cao tên riêng, mã định danh, địa danh hành chính, ngày tháng và thuật ngữ y khoa.
- **Thách thức đặc thù của tiếng Việt trên bộ dữ liệu:**
  1. **Ranh giới từ phức tạp:** Khác tiếng Anh, khoảng trắng ngăn cách âm tiết chứ không phải ranh giới từ (từ đơn âm vs. từ ghép đa âm).
  2. **Mã hóa dấu thanh Unicode:** Có thể lẫn lộn giữa chuẩn dựng sẵn **NFC** và tổ hợp **NFD**.
  3. **Tỷ lệ OOV & mất cân bằng lớp nghiêm trọng:** Nhãn `O` chiếm tới **79.05%** tổng số token tập huấn luyện; các lớp như `JOB`, `TRANSPORTATION`, `NAME` có số lượng mẫu rất ít so với `LOCATION` và `PATIENT_ID`.

### 2.2. Pipeline tiền xử lý dùng chung
Thực hiện trong `scripts/download_data.py` và `src/data_loader/conll_dataset.py` để đảm bảo cả 3 nhánh dùng chung dữ liệu sạch:
1. Tải dữ liệu gốc từ kho `VinAIResearch/PhoNER_COVID19` cho cả hai cấp độ `word` và `syllable`.
2. **Chuẩn hóa Unicode NFC** và loại bỏ khoảng trắng thừa.
3. **Chuyển đổi `IOB1 -> IOB2`** lũy đẳng (đảm bảo mọi thực thể luôn mở đầu bằng `B-`, không có chuyển tiếp vi phạm).
4. Xuất file chuẩn CoNLL 2 cột phân cách bằng ký tự `Tab` tại `data/processed/{word,syllable}/{train,dev,test}.conll`.
5. **Chống rò rỉ dữ liệu (No Data Leakage):** Từ điển từ, ký tự và tập từ vựng In-Vocab chỉ được xây dựng duy nhất từ tập **Train** (4.671 từ duy nhất viết thường ở mức `word`).

### 2.3. Thống kê tổng quan các tập dữ liệu

| Tập | Số câu | Token (`word`) | Token (`syllable`) | Số thực thể | Độ dài câu (p95, word) | Tỷ lệ thực thể OOV (`word` / `syllable`) |
|---|---:|---:|---:|---:|---:|---:|
| **Train** | 5.027 | 132.511 | 167.541 | 15.767 | 50.0 | 0.00% / 0.00% |
| **Dev** | 2.000 | 56.283 | 71.325 | 7.478 | — | — |
| **Test** | 3.000 | 85.678 | 108.354 | 11.735 | 55.0 | **11.84%** (1.389) / **7.35%** (863) |
| **Tổng** | **10.027** | **274.472** | **347.220** | **34.980** | — | — |

### 2.4. Phân bố chi tiết 10 loại thực thể

| STT | Nhãn thực thể | Mô tả & Quy tắc gán nhãn chính | Train | Dev | Test |
|---:|---|---|---:|---:|---:|
| 1 | `LOCATION` | Địa danh, đơn vị hành chính (kèm từ loại: *tỉnh, quận, phường*), công trình/bệnh viện khi chỉ nơi chốn | 5.398 | 2.737 | 4.441 |
| 2 | `PATIENT_ID` | Chỉ lấy phần số/mã bệnh nhân cấp quốc gia (`416`, `BN990`), không lấy chữ `bệnh nhân` | 3.240 | 1.276 | 2.005 |
| 3 | `DATE` | Ngày tháng (`15-3`, `31/7`, kèm năm nếu có), tách khoảng thời gian | 2.549 | 1.103 | 1.654 |
| 4 | `SYMPTOM_AND_DISEASE` | Triệu chứng lâm sàng & bệnh nền kèm mức độ; **không** gán tên virus (`COVID-19`, `nCoV`) hay phương pháp điều trị (`ECMO`) | 1.439 | 766 | 1.136 |
| 5 | `ORGANIZATION` | Cơ quan chính phủ, UBND/Sở Y tế, công ty; bệnh viện/trường học khi đóng vai trò **chủ ngữ hành động** hoặc kèm chức vụ | 1.137 | 551 | 771 |
| 6 | `AGE` | Con số tuổi (`55`), không lấy chữ `tuổi` (trừ tuổi tính theo `tháng`/`ngày` thì lấy kèm đơn vị) | 682 | 361 | 582 |
| 7 | `GENDER` | Giới tính (`nam`, `nữ`) của bệnh nhân/người tiếp xúc; không lấy danh xưng (`ông`, `bà`) | 542 | 277 | 462 |
| 8 | `NAME` | Tên riêng (thường viết tắt `N.H.N.`) của bệnh nhân/người tiếp xúc; không lấy danh xưng hay tên người phát ngôn | 349 | 188 | 318 |
| 9 | `TRANSPORTATION` | Chỉ lấy số hiệu chuyến bay, biển số xe (`VN0054`, `51B-142.48`); không lấy từ loại (`chuyến bay`, `xe khách`) | 226 | 87 | 193 |
| 10 | `JOB` | Nghề nghiệp cụ thể gắn với bệnh nhân (`du học sinh`, `phi công`); không lấy từ chung chung (`nhân viên`, `chuyên gia` đứng một mình) | 205 | 132 | 173 |
| | **Tổng cộng** | | **15.767** | **7.478** | **11.735** |

> **Nhận xét dữ liệu:** Phân bố thực thể rất lệch — riêng 3 lớp `LOCATION` + `PATIENT_ID` + `DATE` đã chiếm hơn **68%** tổng số thực thể tập Test, trong khi `JOB` chỉ có 173 mẫu và `TRANSPORTATION` có 193 mẫu. Do đó cần báo cáo đồng thời **Micro-F1** và **Macro-F1**.

---

## 3. Nhánh LLM (In-Context Learning)

### 3.1. Tổng quan & Kiến trúc Pipeline (`src/llm_experiments/`)
Khác với Nhánh 1 (BiLSTM-CRF) và Nhánh 2 (PhoBERT / XLM-R) cần huấn luyện trên tập Train, nhánh LLM tiếp cận bài toán theo hướng **không huấn luyện (zero-training / In-Context Learning)** thông qua API.

**Luồng xử lý 4 bước:**
1. **Xây dựng Prompt (`prompts/prompt_templates.py` & `retriever.py`):** Đọc cấu hình từ `phoner_zero_shot.json` hoặc `phoner_few_shot.json` (100% quy tắc & ví dụ chuẩn từ *Annotation Guidelines* PDF, bỏ dấu `_` trước khi gửi câu), ghép hướng dẫn 10 nhãn + ví dụ minh họa (4 ví dụ tĩnh cho Static Few-shot, hoặc **8 ví dụ động truy xuất bằng BM25** từ `train.conll` cho Dynamic Few-shot) + lô câu đầu vào.
2. **Gom nhóm & Gọi API theo Mini-Batch (`run_llm_eval.py` & `retriever.py`):**
   - Mô hình đánh giá chính: **`Gemini 3.5 Flash Lite`** (Google AI Studio).
   - Xử lý gom lô **`batch_size = 10` câu/request** (gắn `id` từ `0..9`), có cơ chế **Clustered Batching** (gom 10 câu tương đồng TF-IDF vào cùng batch để bộ 8 ví dụ BM25 trúng ngữ cảnh cả lô), ép **`responseSchema`** chuẩn 10 nhãn PhoNER, kèm **retry** và **resume** lưu checkpoint trung gian để chạy trọn vẹn toàn bộ **2.000 câu Dev** & **3.000 câu Test**.
   - Ngoài ra `LLMClient` còn hỗ trợ đa nhà cung cấp (Gemini, NVIDIA NIM, Groq, OpenAI, Mock) và tích hợp trực tiếp vào Web Demo Streamlit.
3. **Trích xuất JSON chịu lỗi (`parser.py` — `extract_json_from_text`):**
   - Tự động bóc tách khối markdown `` ```json ... ``` ``, dọn dấu phẩy thừa (trailing comma), fallback cứu các object `{...}` rời rạc hoặc định dạng suy luận nếu mô hình trả về sai cấu trúc mảng.
4. **Ánh xạ ngược về chuỗi IOB2 (`parser.py` — `entities_to_bio_tags`):**
   - Chuẩn hóa token (xử lý dấu gạch dưới `_` ở mức từ, fallback bỏ khoảng trắng quanh dấu câu tách rời như `24-7` ↔ `24 - 7`) và ưu tiên khớp các thực thể dài trước để tránh chồng lấn (overlap).
   - **Khử nhập nhằng khi 1 chuỗi xuất hiện nhiều lần trong câu** (VD: con số `20` vừa có thể là tuổi vừa là ngày):
     1. Ưu tiên khớp theo trường **`context`** (2–4 từ gốc bao quanh thực thể) do LLM trả về.
     2. Nếu không có hoặc không khớp `context`, dùng hàm chấm điểm ngữ cảnh lân cận `_score_candidate_span` (kiểm tra từ liền trước/liền sau cho `AGE`, `PATIENT_ID`, `DATE`, `LOCATION`, `TRANSPORTATION`).

### 3.2. Thiết kế Prompt: Zero-shot vs. Static Few-shot vs. Dynamic Few-shot
- **Zero-shot (`phoner_zero_shot.json`):** Cung cấp `system_instruction`, định nghĩa chi tiết kèm quy tắc biên cho cả 10 nhãn theo đúng *Annotation Guidelines* của PhoNER_COVID19, 4 quy tắc bắt buộc (chọn span dài nhất khi overlap, chuỗi con chính xác, chỉ xuất mảng JSON, kèm trường `context` cho thực thể ngắn) và khung `output_format`.
- **Static Few-shot (`phoner_few_shot.json`):** Giữ nguyên toàn bộ phần đặc tả trên và bổ sung **4 ví dụ minh họa chuẩn JSON** được chọn lọc để bao phủ các ca dễ nhầm lẫn (phân biệt `PATIENT_ID` & `AGE` kèm `context`, `ORGANIZATION` vs `LOCATION`, tách cấp hành chính, loại trừ tên virus/điều trị/phủ định).
- **Dynamic Few-shot + Clustered Batching + Schema:** Thay 4 ví dụ tĩnh bằng **8 ví dụ động** truy xuất bằng **BM25** từ tập `train.conll` cho từng cụm **10 câu tương đồng TF-IDF**, tách `systemInstruction` riêng và bật `responseSchema` của Gemini API để ép đúng 10 nhãn PhoNER.

### 3.3. Kết quả thực nghiệm trên toàn bộ 2.000 câu Dev & 3.000 câu Test (11.735 thực thể)

#### So sánh tổng quan với hai nhánh học sâu

| Mô hình | Chế độ / Kiến trúc | Dev F1 (2.000) | Test P | Test R | Test F1 | Macro F1 | In-Vocab F1 | OOV F1 | Latency (ms/câu) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LLM Dynamic Few-shot** | Gemini 3.5 (BM25 + Cluster + Schema) | **91.79%** | **92.07%** | **91.56%** | **91.81%** | **88.90%** | **92.35%** | **87.67%** | 606.83 |
| **LLM Static Few-shot** | Gemini 3.5 Flash Lite (Word) | 88.87% | 89.04% | 90.07% | 89.55% | 86.05% | 89.81% | 87.56% | 415.65 |
| **LLM Zero-shot** | Gemini 3.5 Flash Lite (Word) | 87.61% | 88.92% | 88.90% | 88.91% | 86.05% | 89.17% | 86.90% | 803.51 |
| *Đối chiếu: BiLSTM-CRF* | *BiLSTM-CRF (Word + Char-CNN)* | *93.20%* | *93.05%* | *92.20%* | *92.63%* | *89.32%* | *94.13%* | *80.83%* | *3.11* |
| *Đối chiếu: XLM-R-CRF* | *XLM-RoBERTa (Syllable + CRF)* | *95.93%* | *95.38%* | *95.63%* | *95.51%* | *93.96%* | *95.79%* | *91.94%* | *11.33* |
| *Đối chiếu: PhoBERT-CRF* | *PhoBERT-base-v2 (Word + CRF)* | *96.30%* | *95.87%* | *95.99%* | **95.93%** | **94.56%** | **96.39%** | **92.54%** | *8.20* |

#### Hiệu năng chi tiết của LLM trên từng loại thực thể (3.000 câu Test)

| Loại thực thể | Support | Dynamic Few-shot | Static Few-shot | Zero-shot | Nhận xét ngắn |
|---|---:|---:|---:|---:|---|
| `PATIENT_ID` | 2.005 | 97.38% | 97.80% | **97.88%** | Rất mạnh, ngang ngửa BiLSTM-CRF (97.42%) |
| `TRANSPORTATION` | 193 | **98.96%** | 96.86% | 96.32% | **Cao nhất cả 3 nhánh**, vượt PhoBERT-CRF (98.71%) |
| `DATE` | 1.654 | **97.28%** | 93.54% | 93.84% | Dynamic + sửa khớp dấu gạch ngang tăng **+3.74%** |
| `LOCATION` | 4.441 | **91.55%** | 89.18% | 86.98% | Dynamic tăng +2.37% so với Static Few-shot |
| `GENDER` | 462 | **89.75%** | 89.12% | 88.00% | Ổn định |
| `NAME` | 318 | **89.97%** | 87.34% | 86.57% | Vượt BiLSTM-CRF (87.22%) **+2.75%** |
| `SYMPTOM_AND_DISEASE` | 1.136 | 86.47% | 86.66% | **87.51%** | **Vượt BiLSTM-CRF (84.18%)** nhờ tri thức y khoa tổng quát |
| `AGE` | 582 | **91.82%** | 83.74% | 88.79% | Dynamic giảm mạnh đoán thừa, tăng **+8.08%** |
| `ORGANIZATION` | 771 | **81.58%** | 77.31% | 74.69% | Dynamic tăng **+4.27%**, thu hẹp cách biệt với BiLSTM (84.97%) |
| `JOB` | 173 | **64.20%** | 58.93% | 59.94% | Dynamic tăng **+5.27%**, tiệm cận BiLSTM (65.06%) |
| **Macro-F1** | **11.735** | **88.90%** | **86.05%** | **86.05%** | Dynamic tăng **+2.85%** |

### 3.4. Phân tích lỗi định lượng & định tính (Span-level Error Analysis)

#### Phân rã 5 nhóm lỗi trên 11.735 thực thể chuẩn

| Loại lỗi | LLM Dynamic | LLM Static Few-shot | LLM Zero-shot | BiLSTM-CRF | PhoBERT-CRF |
|---|---:|---:|---:|---:|---:|
| **Exact Match** *(khớp hoàn toàn)* | 10.745 | 10.570 | 10.432 | 10.820 | **11.265** |
| **False Positive / Hallucination** *(đoán thừa)* | 448 | 686 | 644 | 329 | **197** |
| **False Negative / Omission** *(bỏ sót)* | 512 | 550 | 647 | 436 | **182** |
| **Boundary Error** *(đúng nhãn, lệch biên)* | 323 | 423 | 437 | 327 | **192** |
| **Type Error** *(đúng biên, sai nhãn)* | 122 | 136 | 154 | 111 | **78** |
| **Boundary + Type Error** *(lệch cả hai)* | 33 | 56 | 65 | 41 | 18 |
| **Tổng số sự kiện lỗi** | **1.438** | **1.851** | **1.947** | **1.244** | **667** |

#### Các mẫu lỗi điển hình của LLM
1. **Đoán thừa (False Positive / Hallucination — nguồn lỗi lớn nhất):**
   - Ví dụ: *"...Bệnh_nhân này là công_nhân làm_việc ở Công_ty Samsung..."* → Gold gán `công_nhân` là `O`, nhưng LLM bắt thừa thành `JOB`. Tương tự với nhãn `AGE`, LLM có xu hướng bắt cả số tuổi không gắn bệnh nhân định danh (khiến Precision của `AGE` ở Few-shot chỉ còn 72.49%).
2. **Lệch ranh giới (Boundary Error — thường là cắt ngắn span):**
   - Ví dụ: *"...tràn khí màng phổi đã dẫn_lưu ."* → Gold là `tràn khí màng phổi đã dẫn_lưu` (`SYMPTOM_AND_DISEASE`), nhưng LLM cắt ngắn chỉ lấy `tràn khí màng phổi`.
3. **Nhầm lẫn ngữ nghĩa `ORGANIZATION` ↔ `LOCATION`:**
   - Ví dụ: *"...được chuyển sang Khoa_Y học Nhiệt_đới của Bệnh_viện Đà_Nẵng..."* → Gold gán `Bệnh_viện Đà_Nẵng` là `ORGANIZATION`, nhưng LLM gán là `LOCATION`. Đây là cặp nhầm lẫn phổ biến nhất.

### 3.5. Đánh giá tổng kết nhánh LLM
- **Ưu điểm:**
  - **Không cần huấn luyện trọng số (zero-training):** Triển khai nhanh cho miền/nhãn mới; với **Dynamic BM25 Few-shot + Clustered Batching + `responseSchema`**, LLM đạt **91.81% Micro-F1** (`91.79%` trên Dev), tiệm cận sát `BiLSTM-CRF` (`92.63%`, chỉ còn cách 0.82%).
  - **Tổng quát hóa từ lạ (OOV) ấn tượng:** OOV F1 đạt **87.67%**, **cao hơn BiLSTM-CRF (80.83%) tới +6.84 điểm F1**, nổi bật ở `TRANSPORTATION` (`98.96%`, cao nhất cả 3 nhánh), `SYMPTOM_AND_DISEASE` (`86.47%`–`87.51%`) và `NAME` (`89.97%`).
  - **Tác dụng rõ rệt của Dynamic Few-shot + Clustered Batching:** Nâng Micro-F1 từ `89.55%` (Static Few-shot) lên `91.81%` (**+2.26%**), giảm **413 lỗi (-22.3%)** (`1,851` → `1,438`), đặc biệt giảm 34.7% lỗi đoán thừa (`686` → `448`) và 23.6% lỗi lệch biên (`423` → `323`).
- **Hạn chế:**
  - **Vẫn thua mô hình fine-tuned về độ chính xác biên & tổ chức:** Tổng số lỗi (`1.438`) vẫn cao gấp ~2.16 lần PhoBERT-CRF (`667`), nhất là ở `JOB` (`64.20%`) và `ORGANIZATION` (`81.58%`).
  - **Độ trễ cao & phụ thuộc API:** `606.83 ms/câu` (chậm hơn PhoBERT-CRF ~74 lần và BiLSTM-CRF ~195 lần), chưa phù hợp để thay thế hoàn toàn mô hình fine-tuned trong hệ thống production thông lượng lớn.
