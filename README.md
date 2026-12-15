# VietnameseNER — Nhận dạng Thực thể có tên Tiếng Việt (Đề tài 7)

Đồ án môn học **Học sâu (Deep Learning)** — Trường Đại học Công nghệ, ĐHQGHN (VNU-UET).
Triển khai và đối chiếu thực nghiệm ba trường phái tiếp cận cho bài toán Nhận dạng thực thể có tên (NER) tiếng Việt trên bộ dữ liệu **PhoNER_COVID19** (3.000 câu kiểm thử, 11.735 thực thể chuẩn, 10 loại nhãn):
1. **Nhánh 1 — BiLSTM-CRF (tự cài đặt từ đầu):** Word Embedding + Char-CNN / Char-BiLSTM + BiLSTM 2 lớp + Linear-Chain CRF (Log-Sum-Exp Forward, Viterbi, ràng buộc BIO).
2. **Nhánh 2 — Pretrained Transformers:** `PhoBERT` (`vinai/phobert-base-v2`, mức từ) và `XLM-RoBERTa` (`xlm-roberta-base`, mức âm tiết & từ) với cơ chế đồng bộ subword đầu tiên (`First-Subword Gather`), Linear / CRF head.
7. **Nhánh 3 — LLM In-Context Learning:** Đánh giá `Gemini 3.5 Flash Lite` ở ba chế độ (Zero-shot, Static Few-shot, và **Dynamic BM25 Few-shot + Clustered Batching + `responseSchema`**) trên toàn bộ 2.000 câu Dev và 3.000 câu Test, kèm phân tích lỗi span và Web Demo Streamlit.

- **Weights & Biases (log huấn luyện 25 runs):** `hoangcongtbinh-uet/vietnamese-ner`

---

## Thành viên nhóm

| Thành viên | MSSV | Vai trò chính | Đóng góp |
|---|---|---|---:|
| Nguyễn Minh Huy | `24022356` | Pipeline dữ liệu CoNLL, EDA, tự cài đặt BiLSTM-CRF & 27 unit tests | 33% |
| Nguyễn Công Anh | `24022254` | Kiến trúc `TransformerNER`, hạ tầng đánh giá `seqeval` + OOV, 8 unit tests | 34% |
| Nguyễn Hoàng Công | `24022272` | Nhánh LLM (Zero-shot / Few-shot), phân tích lỗi, Web Demo Streamlit & báo cáo ACL | 33% |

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

## 1. Cài đặt môi trường

```bash
pip install -r requirements.txt
```

Nếu chạy nhánh LLM (Gemini API) hoặc đồng bộ W&B, tạo file `.env` ở thư mục gốc:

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
python scripts/train_phobert.py --config configs/phobert.yaml --use_crf
python scripts/train_phobert.py --config configs/xlm_r.yaml --use_crf
```

Hoặc chạy hàng loạt các kịch bản ablation / tuning trong `configs/experiments.yaml`:
```bash
python scripts/run_experiments.py --tag core ablation --use_wandb
```

### Nhánh 3: Đánh giá LLM (Zero-shot, Static Few-shot & Dynamic Few-shot trên 3.000 câu Test)
```bash
python src/llm_experiments/run_llm_eval.py \
  --input_file data/processed/word/test.conll \
  --output_file outputs/llm_predictions_gemini35_flash_lite_fewshot_dynamic_cluster_batch10_full.txt \
  --dataset phoner --shot_type few_shot --batch_size 10 \
  --dynamic_few_shot --cluster_batches --num_examples 8 --use_schema --resume
```

### Tổng hợp bảng so sánh & vẽ biểu đồ báo cáo
```bash
python scripts/evaluate_all.py --llm_dir outputs
python scripts/generate_report_figures.py
```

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
