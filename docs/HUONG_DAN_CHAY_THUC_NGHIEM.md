# Hướng dẫn chạy thực nghiệm & xuất kết quả theo từng mô hình

Tài liệu này hướng dẫn từng thành viên chạy phần mô hình được phân công, tự động lưu checkpoint, log lên **Weights & Biases (W&B)** và xuất đầy đủ các file kết quả (`metrics.json`, `test_pred.tsv`, `sentence_predictions.json`).

---

## 0. Chuẩn bị chung (trên từng máy)

1. Kéo code mới nhất và cài thư viện:
   ```bash
   git pull origin feat/wandb-logging
   pip install -r requirements.txt
   ```
2. Đăng nhập W&B (chỉ cần chạy 1 lần):
   ```bash
   wandb login
   ```
   > **Lưu ý:** Nếu nhóm log chung vào 1 workspace/team trên W&B, thay `<ENTITY>` bằng username/team W&B chung. Nếu mỗi người log vào tài khoản riêng, **bỏ** cờ `--wandb_entity <ENTITY>` khỏi các lệnh bên dưới.
3. Kiểm tra trước danh sách kịch bản thuộc phần mình (không chạy train):
   ```bash
   python scripts/run_experiments.py --model <bilstm|phobert|xlm-r> --status
   ```

---

## 1. Phần việc: **BiLSTM-CRF**

Chạy toàn bộ các kịch bản BiLSTM-CRF (bản đầy đủ, ablation bỏ Char-CNN, ablation bỏ CRF, đổi Char-BiLSTM, mức syllable và grid tuning):

```bash
python scripts/run_experiments.py --model bilstm --use_wandb --wandb_entity <ENTITY>
```

- Nếu muốn chạy trước các kịch bản chính + ablation (bỏ qua grid search để nhanh hơn):
  ```bash
  python scripts/run_experiments.py --model bilstm --tag core ablation level_compare --use_wandb --wandb_entity <ENTITY>
  ```

---

## 2. Phần việc: **PhoBERT**

Chạy toàn bộ các kịch bản PhoBERT (`vinai/phobert-base-v2`: Linear head, +CRF head, đóng băng backbone và grid tuning):

```bash
python scripts/run_experiments.py --model phobert --use_wandb --wandb_entity <ENTITY>
```

- Nếu muốn chạy trước bản chính + ablation (bỏ qua grid search):
  ```bash
  python scripts/run_experiments.py --model phobert --tag core ablation --use_wandb --wandb_entity <ENTITY>
  ```

---

## 3. Phần việc: **XLM-RoBERTa**

Chạy toàn bộ các kịch bản XLM-R (`xlm-roberta-base`: syllable Linear, syllable +CRF, word Linear):

```bash
python scripts/run_experiments.py --model xlm-r --use_wandb --wandb_entity <ENTITY>
```

---

## 4. Phần việc: **LLM (Few-shot / Zero-shot)**

Đảm bảo file `.env` có `GEMINI_API_KEY` (hoặc truyền `--provider` và `--api_key` tương ứng), sau đó chạy đánh giá trên đúng tập test chung:

- **Few-shot (bắt buộc):**
  ```bash
  python src/llm_experiments/run_llm_eval.py \
    --input_file data/processed/word/test.conll \
    --output_file outputs/llm_predictions_few_shot.txt \
    --dataset phoner \
    --shot_type few_shot \
    --batch_size 20 \
    --resume \
    --use_wandb \
    --wandb_entity <ENTITY>
  ```
- **Zero-shot (tùy chọn mở rộng):**
  ```bash
  python src/llm_experiments/run_llm_eval.py \
    --input_file data/processed/word/test.conll \
    --output_file outputs/llm_predictions_zero_shot.txt \
    --dataset phoner \
    --shot_type zero_shot \
    --batch_size 20 \
    --resume \
    --use_wandb \
    --wandb_entity <ENTITY>
  ```

---

## 5. Thống kê dữ liệu & Tổng hợp bảng so sánh cuối

1. **Xuất thống kê dữ liệu (`train / dev / test` cho cả `word` và `syllable`):** *(chỉ cần 1 người chạy 1 lần)*
   ```bash
   python notebooks/eda.py
   ```
   → Sinh ra `outputs/dataset_stats.json`.

2. **Tổng hợp bảng so sánh toàn bộ mô hình (bao gồm cả LLM):** *(chạy sau khi gom thư mục `checkpoints/` và `outputs/`)*
   ```bash
   python scripts/evaluate_all.py --llm_dir outputs
   ```
   → Sinh ra `outputs/comparison_table.md` và `outputs/comparison_metrics.json`.

---

## 6. Ghi chú hữu ích khi chạy
- Nếu máy bị tắt ngang khi đang train, chỉ cần chạy lại đúng lệnh `run_experiments.py` ban đầu — script sẽ tự **SKIP** các kịch bản đã xong (`DONE`) và **RESUME** từ `latest.pt` cho kịch bản đang chạy dở.
- Nếu muốn đồng bộ lại dữ liệu đã train sẵn lên W&B mà không cần train lại:
  ```bash
  python scripts/sync_wandb.py --wandb_entity <ENTITY>
  ```
