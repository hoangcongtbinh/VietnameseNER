# Chiến lược Tinh chỉnh & Nâng cao Chỉ số F1 trên Bộ Dữ liệu PhoNER_COVID19

Tài liệu này tổng hợp các kỹ thuật tối ưu từ dữ liệu, biểu diễn đầu vào, kiến trúc mô hình đến giải mã đầu ra nhằm cải thiện điểm **F1-score** tổng thể và khắc phục điểm nghẽn trên các lớp thực thể hiếm, giàu ngữ cảnh (đặc biệt là nhãn **`JOB`**).

---

## 1. Xử lý Mất cân bằng & Tăng cường Dữ liệu (Data-Centric)

Trên bộ dữ liệu PhoNER_COVID19, sự phân bổ giữa các nhãn có độ chênh lệch rất lớn (ví dụ: `LOCATION` có $4.441$ mẫu, `PATIENT_ID` có $2.005$ mẫu, trong khi `JOB` chỉ có $173$ mẫu và `TRANSPORTATION` có $193$ mẫu).

* **Tăng cường dữ liệu bằng thay thế thực thể theo ngữ cảnh (Contextual Entity Replacement):**
  * Trích xuất các câu chứa thực thể thiểu số (`JOB`, `TRANSPORTATION`, `NAME`).
  * Thay thế cụm từ thực thể gốc bằng danh sách các từ/cụm từ cùng loại đa dạng hơn (ví dụ: thay *"công nhân"* bằng *"nhân viên kiểm dịch"*, *"tài xế công nghệ"*, *"giáo viên tiểu học"*) nhưng giữ nguyên khung câu định danh bệnh nhân xung quanh (*"Bệnh nhân X, nghề nghiệp [JOB], trú tại..."*).
  * Giúp nhân số lượng mẫu huấn luyện lên $3\times - 4\times$ mà vẫn bảo toàn quy tắc gán nhãn gốc.
* **Lấy mẫu lặp có trọng số (Weighted Oversampling):**
  * Sử dụng `WeightedRandomSampler` trong PyTorch hoặc nhân bản $2\times - 3\times$ các câu chứa nhãn hiếm trong tập huấn luyện để tăng tần suất cập nhật gradient cho các lớp thiểu số.
* **Chuẩn hóa văn bản & Kiểm soát lỗi tách từ tiếng Việt:**
  * Đồng bộ quy tắc đặt dấu thanh tiếng Việt (ví dụ: *hoà* $\rightarrow$ *hòa*) để tránh phân mảnh bảng từ vựng và đặc trưng ký tự.
  * Kiểm tra hiện tượng bộ tách từ tự động (như VnCoreNLP/Underthesea) gộp nhầm từ chỉ nghề nghiệp với từ bên cạnh làm lệch ranh giới `B-JOB`/`I-JOB`.

---

## 2. Nâng cấp Biểu diễn Đầu vào cho BiLSTM-CRF

Với mô hình `BiLSTM-CRF` tự cài đặt từ đầu (`4.24M` tham số), việc khởi tạo `Word Embedding 300d` ngẫu nhiên từ phân phối đều $U(-\sqrt{3/d}, +\sqrt{3/d})$ khiến mô hình gặp hạn chế khi gặp các từ nghề nghiệp hoặc tên riêng chỉ xuất hiện ở tập kiểm thử.

* **Nạp Pre-trained Word Embedding (`PhoW2V` / `fastText` 300d):**
  * Thay thế ma trận khởi tạo ngẫu nhiên bằng trọng số tiền huấn luyện **PhoW2V** (300 chiều).
  * Nhờ học trên kho báo chí tiếng Việt khổng lồ, các từ cùng trường nghĩa (*bác sĩ, y tá, điều dưỡng, dược sĩ, kỹ thuật viên*) đã nằm sẵn gần nhau trong không gian vector, giúp BiLSTM nhận diện đúng thực thể ngay cả khi từ đó vắng mặt trong $173$ mẫu huấn luyện.
* **Tích hợp từ điển nghề nghiệp & quy tắc định dạng (Gazetteer & Orthographic Features):**
  * Xây dựng tập từ khóa tiền tố nghề nghiệp phổ biến (*bác sĩ, nhân viên, công nhân, giáo viên, tài xế, cán bộ, sinh viên, tiểu thương...*).
  * Mã hóa thành vector đặc trưng nhị phân nhỏ (đánh dấu từ nằm trong từ điển, viết hoa chữ cái đầu, chứa chữ số) và ghép nối trực tiếp vào vector đầu vào $x_t \in \mathbb{R}^{350}$ trước khi đưa vào tầng BiLSTM.
* **Multi-scale Char-CNN:**
  * Mở rộng nhánh `Char-CNN (k=3)` thành kiến trúc đa kích thước cửa sổ $k \in \{2, 3, 4\}$ chạy song song để bắt đồng thời các cụm 2, 3 và 4 ký tự đặc trưng của tiếng Việt và thuật ngữ y tế.

---

## 3. Chuyển giao Tri thức & Tinh chỉnh Kiến trúc Mô hình

* **Chưng cất tri thức (Knowledge Distillation) từ PhoBERT sang BiLSTM-CRF:**
  * Sử dụng mô hình `PhoBERT-CRF` (`94.56%` Macro-F1) làm mạng giáo viên (Teacher) để xuất ma trận điểm phát xạ mềm $P_{\text{teacher}} \in \mathbb{R}^{T \times K}$ trên tập huấn luyện.
  * Huấn luyện `BiLSTM-CRF` tối ưu hàm mất mát tổng hợp giữa hàm mất mát nhãn cứng $\mathcal{L}_{\text{CRF}}$ và phân kỳ KL giữa ma trận phát xạ của Student và Teacher:
    $$\mathcal{L}_{\text{total}} = \alpha \mathcal{L}_{\text{CRF}}(X, y^*) + (1 - \alpha) \mathcal{L}_{\text{KL}}\left(P_{\text{student}} \,\|\, P_{\text{teacher}}\right)$$
  * Giúp mô hình gọn nhẹ `4.24M` tham số tiếp thu khả năng phân giải ngữ cảnh sâu của Transformer mà không làm tăng độ trễ suy luận.
* **Mở rộng ngữ cảnh liên câu (Cross-Sentence Context) cho PhoBERT / XLM-R:**
  * Nhiều bản tin dịch tễ tách thông tin định danh bệnh nhân sang câu trước (*"Bệnh nhân 512 nhập viện ngày 10/8. Người này hiện làm nhân viên bảo vệ."*).
  * Khi tinh chỉnh Transformer, ghép thêm câu đứng ngay trước làm ngữ cảnh đầu vào (chỉ tính hàm mất mát CRF trên các token của câu chính) để mô hình phân biệt chính xác nghề nghiệp của bệnh nhân (`JOB`) với người liên quan nói chung (`O`).

---

## 4. Tối ưu hóa Tầng Giải mã CRF & Hậu xử lý

* **Điều chỉnh ngưỡng thiên lệch đầu ra (Logit Bias Tuning):**
  * Với các lớp thiểu số như `JOB`, mô hình thường có xu hướng bảo thủ (Precision cao nhưng Recall thấp do dự đoán thiên về `O`).
  * Trên tập `validation`, tìm kiếm một hệ số cộng thêm $\Delta b \in [0.2, 1.0]$ vào cột điểm phát xạ $P_{t, \text{B-JOB}}$ và $P_{t, \text{I-JOB}}$ trước khi đưa qua thuật toán Viterbi để cân bằng lại điểm cắt giữa Precision và Recall.
* **Kích hoạt ràng buộc chuyển tiếp IOB2 (`constrain_bio=True`):**
  * Phạt nặng ($-10^4$) các cặp chuyển tiếp sai quy tắc như `O -> I-JOB` hoặc `B-ORG -> I-JOB` để đảm bảo tính toàn vẹn của các cụm danh từ nghề nghiệp dài ($3 - 5$ từ), tránh hiện tượng đứt gãy thực thể ở giữa.
* **Tổ hợp mô hình (Model Ensembling):**
  * Kết hợp ma trận điểm phát xạ chuẩn hóa của nhiều biến thể mô hình khác nhau (ví dụ: `PhoBERT-CRF` + `XLM-R-CRF` + `BiLSTM-CRF`) trước khi chạy giải mã Viterbi cuối cùng để giảm phương sai dự đoán trên các câu nhập nhằng.

---

## 5. Bảng tổng hợp mức độ ưu tiên triển khai

| Kỹ thuật | Đối tượng áp dụng | Độ phức tạp | Tác động kỳ vọng lên F1 |
| :--- | :--- | :---: | :--- |
| **Nạp Pre-trained `PhoW2V` (300d)** | BiLSTM-CRF | Thấp | Tăng mạnh F1 trên `JOB`, `NAME`, `ORGANIZATION` |
| **Contextual Entity Replacement + Oversampling** | Cả BiLSTM & Transformer | Thấp | Cải thiện trực tiếp Recall cho `JOB` và `TRANSPORTATION` |
| **Logit Bias Tuning trên tập Validation** | Cả BiLSTM & Transformer | Rất thấp | Cân bằng nhanh Precision/Recall cho lớp hiếm |
| **Knowledge Distillation từ PhoBERT** | BiLSTM-CRF | Trung bình | Thu hẹp đáng kể khoảng cách F1 với Transformer |
| **Cross-Sentence Context** | PhoBERT / XLM-R | Trung bình | Giải quyết triệt để lỗi nhập nhằng chủ thể liên câu |