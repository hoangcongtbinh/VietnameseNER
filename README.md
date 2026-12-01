# VietnameseNER

## Thử mô hình trên máy local

Kích hoạt môi trường ảo rồi chạy server với checkpoint `best.pt`:

```powershell
.\.venv_cuda\Scripts\python.exe .\scripts\serve_model.py
```

Mở [http://127.0.0.1:8000](http://127.0.0.1:8000), nhập văn bản tiếng Việt và chọn **Phân tích văn bản**. Server chỉ lắng nghe trên máy local. Nhấn `Ctrl+C` trong terminal để dừng.

Có thể chọn checkpoint, cổng hoặc thiết bị khác:

```powershell
.\.venv_cuda\Scripts\python.exe .\scripts\serve_model.py --checkpoint .\checkpoints\bilstm_crf\latest.pt --port 8001 --device cpu
```

Endpoint `POST /api/predict` nhận JSON dạng `{"text":"..."}` và trả về danh sách token, nhãn BIO cùng các thực thể được phát hiện.