# Chạy lại thí nghiệm cho hai bảng kết quả chính

Làm việc từ thư mục gốc của bản clone với Python 3.10 trở lên. Các bước dưới đây tải dữ liệu từ [kho PhoNER_COVID19 của VinAI](https://github.com/VinAIResearch/PhoNER_COVID19), huấn luyện lại bốn mô hình và chạy lại ba cấu hình Gemini trên toàn bộ 3.000 câu Test. Dùng GPU cho các lượt huấn luyện Transformer. Kết quả và độ trễ có thể thay đổi theo thiết bị, phiên bản thư viện và phản hồi API.

Để dựng lại đúng các số liệu đã báo cáo, chạy `python scripts/reproduce_main_results.py` như trong [README](../README.md).

## 1. Cài đặt và tải dữ liệu

Trên Windows PowerShell, có thể đặt `$env:PYTHONUTF8 = "1"` để Python hiển thị tiếng Việt trong log.

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
```

Script tải và chuẩn hóa các tập train, dev và test ở cả mức từ và mức âm tiết vào `data/processed/`. Tập train ở từng mức được dùng để tính In-Vocab F1 và OOV F1.

## 2. Huấn luyện bốn cấu hình

Để chạy BiLSTM mà không cần đăng nhập W&B, đặt `WANDB_MODE=disabled` trong phiên terminal. Dùng `export WANDB_MODE=disabled` trên Bash hoặc `$env:WANDB_MODE = "disabled"` trên PowerShell.

```bash
python scripts/train_bilstm.py --config configs/exp_bilstm/dropout_05.yaml --out_dir outputs/reproduction/checkpoints/bilstm_dropout_05
python scripts/train_phobert.py --config configs/phobert.yaml --use_crf true --lr 0.00002 --dropout 0.1 --out_dir outputs/reproduction/checkpoints/phobert_word_crf_best
python scripts/train_phobert.py --config configs/xlm_r.yaml --use_crf true --out_dir outputs/reproduction/checkpoints/xlmr_syllable_crf
python scripts/train_phobert.py --config configs/xlm_r.yaml --use_crf false --out_dir outputs/reproduction/checkpoints/xlmr_syllable_linear
```

Backbone pretrained được tự tải khi huấn luyện. Mỗi thư mục lượt chạy chứa `test_pred.tsv` và `metrics.json`. Trọng số chỉ nằm trong thư mục cục bộ đã được Git bỏ qua.

## 3. Chạy Gemini trên tập Test

Tạo tệp `.env` ở thư mục gốc và đặt `GEMINI_API_KEY` của bạn. Ba lệnh dùng bộ dữ liệu và tập Test mặc định được khai báo trong script.

```bash
python src/llm_experiments/run_llm_eval.py --provider gemini --model gemini-3.5-flash-lite --batch_size 10 --shot_type zero_shot --output_file outputs/reproduction/llm/llm_predictions_gemini35_flash_lite_zeroshot_full.txt
python src/llm_experiments/run_llm_eval.py --provider gemini --model gemini-3.5-flash-lite --batch_size 10 --shot_type few_shot --output_file outputs/reproduction/llm/llm_predictions_gemini35_flash_lite_fewshot_full.txt
python src/llm_experiments/run_llm_eval.py --provider gemini --model gemini-3.5-flash-lite --batch_size 10 --shot_type few_shot --dynamic_few_shot --cluster_batches --num_examples 8 --use_schema --output_file outputs/reproduction/llm/llm_predictions_gemini35_flash_lite_fewshot_dynamic_cluster_batch10_full.txt
```

Có thể thêm `--resume` để tiếp tục một lượt Gemini bị gián đoạn, với cùng cấu hình và tệp đầu ra.

## 4. Tính điểm và xuất bảng

```bash
python scripts/evaluate_all.py --checkpoints_dir outputs/reproduction/checkpoints --llm_outputs_dir outputs/reproduction/llm --out_json outputs/reproduction/metrics.json --out_md outputs/reproduction/comparison.md --out_per_entity_md outputs/reproduction/per_entity.md
python scripts/reproduce_main_results.py --metrics outputs/reproduction/metrics.json --out-dir outputs/reproduction/tables
```

Lệnh đầu tính điểm Strict IOB2 từ các tệp dự đoán và dùng từ vựng train ở mức tương ứng để tính điểm In-Vocab và OOV. Lệnh thứ hai kiểm tra đủ bảy cấu hình với 3.000 câu mỗi cấu hình rồi ghi `main_results.md` và `per_entity_f1.md` vào `outputs/reproduction/tables/`. Tên tệp dự đoán và tên thư mục lượt chạy trong các lệnh trên được dùng để nhận diện từng dòng của bảng. Các tệp mới đều nằm trong các thư mục được Git bỏ qua.
