# VietnameseNER - Nhận dạng Thực thể có tên Tiếng Việt (Đề tài 7)

Đồ án môn học Học sâu - Trường Đại học Công nghệ, ĐHQGHN (VNU-UET).
Triển khai và so sánh ba trường phái tiếp cận cho bài toán Nhận dạng thực thể có tên tiếng Việt trên bộ dữ liệu **PhoNER_COVID19** (3.000 câu kiểm thử, 11.735 thực thể chuẩn, 10 loại nhãn).
1. **Nhánh 1 - BiLSTM-CRF (tự cài đặt từ đầu):** Word Embedding + Char-CNN / Char-BiLSTM + BiLSTM 2 lớp + Linear-Chain CRF (Log-Sum-Exp Forward, Viterbi, ràng buộc BIO).
2. **Nhánh 2 - Pretrained Transformers:** **PhoBERT** (`vinai/phobert-base-v2`, mức từ) và **XLM-RoBERTa** (`xlm-roberta-base`, mức âm tiết & từ) với cơ chế đồng bộ subword đầu tiên (`First-Subword Gather`), Linear / CRF head.
3. **Nhánh 3 - LLM In-Context Learning:** Đánh giá **Gemini 3.5 Flash Lite** ở ba chế độ (Zero-shot, Static Few-shot, và **Dynamic BM25 Few-shot + Clustered Batching + `responseSchema`**) trên toàn bộ 2.000 câu Dev và 3.000 câu Test, kèm phân tích lỗi span và Web Demo Streamlit.

- **Log huấn luyện 25 runs trên Weight & Biases**: [hoangcongtbinh-uet/vietnamese-ner](https://forge.coreweave.com/wandb/hoangcongtbinh-uet/vietnamese-ner/)
- **Báo cáo cuối**: [mở tại đây](/docs/report/Nhom10_DeTai07.pdf)
- **Slide thuyết trình**: [mở tại đây](/docs/slides/index.html)
---

## Thành viên nhóm

| Thành viên | MSSV | Vai trò chính | Đóng góp |
|---|---|---|---:|
| Nguyễn Minh Huy | `24022356` | Xây dựng pipeline chuẩn hóa dữ liệu CoNLL và phân tích dữ liệu. Tự cài đặt hoàn chỉnh kiến trúc BiLSTM-CRF (Char-CNN, Char-BiLSTM, CRF Forward và Viterbi), viết 27 kiểm thử đơn vị và thực hiện 9 cấu hình thí nghiệm trên Weights & Biases. | 33.5% |
| Nguyễn Công Anh | `24022254` | Tinh chỉnh PhoBERT và XLM-RoBERTa đã tiền huấn luyện cho bài toán NER và ghi log thí nghiệm trên Weights & Biases. Triển khai căn chỉnh token theo subword đầu tiên, gắn tầng gán nhãn Linear có hoặc không có CRF, đặt tốc độ học riêng cho backbone và tầng đầu ra, và viết kiểm thử cho pipeline này. Bổ sung Macro-F1 và F1 theo từng loại thực thể vào bộ đánh giá chung `seqeval` (Strict IOB2), đồng thời tích hợp In-Vocab F1 và OOV F1 vào script tổng hợp. | 33% |
| Nguyễn Hoàng Công | `24022272` | Mở rộng ghi log đánh giá và phân tích lỗi thực thể cho cả ba nhánh. Thiết kế prompt và parser cho nhánh LLM, chạy thí nghiệm ở cả ba chế độ (zero-shot, static few-shot và dynamic few-shot) trên 3.000 câu kiểm thử, xây dựng Web Demo Streamlit và tổng hợp báo cáo ACL. | 33.5% |

---

## Cấu trúc thư mục

```text
VietnameseNER/
├── app/                     # Web Demo Streamlit so sánh song song 3 nhánh
├── configs/                 # File cấu hình YAML (bilstm_crf, phobert, xlm_r, experiments)
├── data/                    # Dữ liệu PhoNER_COVID19 (raw và processed word/syllable)
├── docs/report/             # Báo cáo ACL LaTeX (main.tex, custom.bib, figures/)
├── notebooks/               # Script khám phá dữ liệu (eda.py)
├── outputs/                 # Kết quả tổng hợp, thống kê và dự đoán LLM
├── scripts/                 # Script tải dữ liệu, huấn luyện, đánh giá & vẽ biểu đồ
├── src/
│   ├── data_loader/         # Đọc CoNLL, chuẩn hóa NFC/IOB2, đồng bộ subword
│   ├── evaluation/          # Hàm tính Span-level Strict F1 (seqeval) & W&B logger
│   ├── llm_experiments/     # Prompt templates, parser JSON->IOB2, error analysis
│   └── models/              # BiLSTM-CRF tự cài đặt & TransformerNER
└── tests/                   # Bộ kiểm thử đơn vị (pytest)
```

---

## Tái tạo bảng kết quả từ đầu

Chạy tại thư mục gốc của repo, với Python 3.10 trở lên.

```bash
python scripts/reproduce_main_results.py
```

Lệnh đọc [số liệu đánh giá đã lưu](outputs/comparison_metrics.json) và dựng hai bảng của báo cáo trên tập Test 3.000 câu:

- `outputs/reproduced/main_results.md` gồm 7 cấu hình, Micro-F1, Macro-F1, In-Vocab F1, OOV F1, số tham số, cỡ lô và độ trễ.
- `outputs/reproduced/per_entity_f1.md` gồm F1 và số mẫu chuẩn của 10 loại thực thể.

Bước này chỉ cần Python chuẩn. Các điểm F1 và độ trễ lấy từ lượt chạy gốc. Để **tính lại điểm từ dự đoán mới**, dùng [hướng dẫn chạy lại thí nghiệm](docs/reproduce_main_results.md). Dữ liệu PhoNER_COVID19 được tải từ nguồn VinAI và các checkpoint mới được lưu cục bộ.

---

## 1. Cài đặt môi trường

```bash
pip install -r requirements.txt
```

Nếu chạy nhánh LLM qua Gemini API, tạo file `.env` ở thư mục gốc:

```env
GEMINI_API_KEY=your_gemini_api_key
```

---

## 2. Tải và chuẩn hóa dữ liệu

Tải bộ dữ liệu `PhoNER_COVID19`, chuẩn hóa Unicode NFC, chuyển đổi `IOB1 -> IOB2` và xuất ra `data/processed/{word,syllable}/`:

```bash
python scripts/download_data.py
python notebooks/eda.py
```

---

## 3. Huấn luyện và đánh giá

### Chạy kiểm thử đơn vị
```bash
pytest -q
```

### Nhánh 1: BiLSTM-CRF (tự cài đặt từ đầu)
```bash
python scripts/train_bilstm.py --config configs/bilstm_crf.yaml
```

### Nhánh 2: PhoBERT / XLM-RoBERTa
```bash
python scripts/train_phobert.py --config configs/phobert.yaml --use_crf true
python scripts/train_phobert.py --config configs/xlm_r.yaml --use_crf true
```

Hoặc chạy hàng loạt các kịch bản ablation / tuning trong `configs/experiments.yaml`:
```bash
python scripts/run_experiments.py --tag core ablation --use_wandb
```

### Nhánh 3: Đánh giá LLM (Zero-shot, Static Few-shot & Dynamic Few-shot trên 3.000 câu Test)

Chạy thử nghiệm Zero-shot và Static Few-shot với Gemini 3.5 Flash-Lite trên 100 câu đầu của tập Test:

```bash
python scripts/test_gemini35_flash_lite.py
```

Chạy Dynamic Few-shot trên toàn bộ tập Test:

```bash
python src/llm_experiments/run_llm_eval.py \
  --input_file data/processed/word/test.conll \
  --output_file outputs/llm_predictions_gemini35_flash_lite_fewshot_dynamic_cluster_batch10_full.txt \
  --dataset phoner --shot_type few_shot --batch_size 10 \
  --dynamic_few_shot --cluster_batches --num_examples 8 --use_schema --resume
```

### Tổng hợp bảng so sánh & vẽ biểu đồ báo cáo

Để tổng hợp dự đoán của lượt chạy mới, dùng [lệnh tính điểm và xuất bảng](docs/reproduce_main_results.md#4-tính-điểm-và-xuất-bảng). Lệnh dưới đây tạo lại các biểu đồ của báo cáo từ số liệu đã công bố:

```bash
python scripts/generate_report_figures.py
```

Trang [so sánh mô hình](compare.html) nạp số liệu từ `outputs/comparison_metrics.json` khi được phục vụ qua HTTP. Nếu mở tệp HTML trực tiếp, chọn **Nạp kết quả JSON** và chọn tệp đó.

### Khởi chạy Web Demo Streamlit
```bash
streamlit run app/app.py
```

---

## 4. Tóm tắt kết quả chính (3.000 câu Test, Strict IOB2)

| Mô hình | Kiến trúc / Cấp độ | Dev F1 | Test F1 | Macro F1 | In-Vocab F1 | OOV F1 | Latency (ms/câu) |
|---|---|---:|---:|---:|---:|---:|---:|
| `phobert_word_crf_best` | PhoBERT (Word + CRF) | 96.30% | **95.93%** | **94.56%** | **96.39%** | **92.54%** | 8.20 |
| `xlmr_syllable_crf` | XLM-R (Syllable + CRF) | 95.93% | 95.51% | 93.96% | 95.79% | 91.94% | 11.33 |
| `xlmr_syllable_linear` | XLM-R (Syllable + Linear) | 95.81% | 95.14% | 93.59% | 95.36% | 92.44% | 10.31 |
| `bilstm_dropout_05` | BiLSTM-CRF (Word + CNN) | 93.20% | 92.63% | 89.32% | 94.13% | 80.83% | **3.11** |
| `llm_dynamic_fewshot_full` | Gemini 3.5 Dynamic (BM25+Cluster+Schema) | 91.79% | **91.81%** | **88.90%** | 92.35% | **87.67%** | 606.83 |
| `llm_fewshot_full` | Gemini 3.5 Static Few-shot (Word) | 88.87% | 89.55% | 86.05% | 89.81% | 87.56% | 415.65 |
| `llm_zeroshot_full` | Gemini 3.5 Zero-shot (Word) | 87.61% | 88.91% | 86.05% | 89.17% | 86.90% | 803.51 |
