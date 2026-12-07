# 01 — Vision & Scope (Tầm nhìn và phạm vi)

| Mục | Giá trị |
|---|---|
| Tên dự án (tạm) | **ArchLab AI** — phòng thí nghiệm học AI/ML bằng mô phỏng tương tác |
| Phiên bản tài liệu | 0.1 (draft để review) |
| Ngày | 2026-12-07 |
| Dự án tiền nhiệm | ArchLab SAA-C03 (game kéo-thả kiến trúc AWS) |

## 1. Bối cảnh

ArchLab SAA-C03 chứng minh một cách học hiệu quả: **làm tay trên mô phỏng, có mục tiêu rõ ràng, thấy ngay hậu quả**, thay vì chỉ đọc lý thuyết. ArchLab AI áp dụng cùng triết lý cho AI/ML.

Các công cụ hiện có mỗi cái chỉ phủ một mảnh:

| Công cụ | Làm tốt | Thiếu |
|---|---|---|
| TensorFlow Playground | Trực quan hoá MLP trên dữ liệu 2D, chỉnh tham số realtime | Chỉ 1 loại mô hình, không có lộ trình, không có ảnh/âm thanh/LLM |
| nn-playground (debilla) | Biến thể Playground, thêm tuỳ chỉnh | Như trên |
| CNN Explainer, Transformer Explainer | Giải thích sâu 1 kiến trúc | Không luyện tập, không có bài tập có chấm điểm |
| Teachable Machine | Train ảnh/âm thanh/pose bằng webcam | Hộp đen, không dạy bên trong hoạt động thế nào |
| Distill.pub, 3Blue1Brown | Giải thích trực quan rất tốt | Đọc/xem thụ động |

**Khoảng trống**: chưa có một nơi đi từ hồi quy tuyến tính đến fine-tuning LLM, mọi bài đều có thể chỉnh tay, chạy thật trong trình duyệt, có thử thách và chấm điểm.

## 2. Mục tiêu

1. **G1 — Hiểu trực giác**: người học nhìn thấy thuật toán chạy (gradient descent đi xuống, decision boundary thay đổi, attention tập trung vào đâu).
2. **G2 — Phủ rộng các modality**: dữ liệu bảng, chuỗi thời gian, ảnh, âm thanh, video, văn bản/LLM, sinh dữ liệu (generative).
3. **G3 — Phủ vòng đời ML**: dữ liệu → tiền xử lý → chọn mô hình → training → đánh giá → tinh chỉnh (hyperparameter, fine-tune, transfer learning) → suy luận.
4. **G4 — Học qua thử thách**: mỗi lab có mục tiêu đo được (ví dụ "accuracy ≥ 90% với ≤ 50 tham số"), giống round trong ArchLab SAA.
5. **G5 — Chạy hoàn toàn trên trình duyệt**, không cần server GPU, miễn phí, offline được sau lần tải đầu.

## 3. Không phải mục tiêu (Out of scope v1)

- Không phải nền tảng training production hay thay thế Colab/Kaggle.
- Không train LLM lớn từ đầu; LLM chỉ ở mức mô hình nhỏ (tới ~1B tham số chạy WebGPU) và mô hình đồ chơi tự train (char-level GPT vài trăm nghìn tham số).
- Không có tài khoản người dùng, backend, mạng xã hội (tiến độ lưu localStorage/IndexedDB như dự án trước).
- Không luyện thi chứng chỉ cụ thể ở v1 (có thể thêm track AWS ML / Google ML Engineer sau).

## 4. Đối tượng người dùng

| Persona | Mô tả | Nhu cầu chính |
|---|---|---|
| **P1 — Dev chuyển sang AI** (người dùng chính, chính là chủ dự án) | Biết lập trình, toán phổ thông, chưa học ML bài bản | Lộ trình rõ, hiểu bản chất trước khi dùng thư viện |
| P2 — Sinh viên | Đang học môn ML, cần hình dung công thức | Minh hoạ cho từng khái niệm |
| P3 — Người tò mò, không code | Muốn hiểu "AI hoạt động thế nào" | Giao diện kéo-thả, không cần viết code |

## 5. Các khối tính năng chính

1. **Learn** — lộ trình chương/lab có thứ tự, mỗi lab = giải thích ngắn + playground + thử thách.
2. **Playground** — các sandbox tự do theo loại: Neural Net 2D, Regression/Time-series, Image (CNN), Audio, Video/Pose, Text/LLM, Generative, RL.
3. **Pipeline Builder** — kéo-thả khối (dataset → transform → model → loss → optimizer → metric) để dựng mô hình, tương tự board ArchLab SAA.
4. **Data Lab** — nạp/tạo dataset, khám phá dữ liệu (histogram, scatter matrix, correlation, PCA/t-SNE/UMAP).
5. **Ôn tập** — bài học, câu hỏi trắc nghiệm tình huống, flashcard thuật ngữ (giống phần ôn thi của dự án trước).

## 6. Tiêu chí thành công

- Hoàn thành v1 với ≥ 30 lab phủ đủ 7 modality (bảng, chuỗi thời gian, ảnh, âm thanh, video, văn bản/LLM, generative).
- Mỗi lab chạy được trên laptop không GPU rời trong < 60 giây training.
- Chủ dự án tự học hết lộ trình và giải thích lại được mỗi khái niệm cốt lõi (tự đánh giá qua bộ câu hỏi).
- Lighthouse performance ≥ 85 ở trang chủ; lab nặng (LLM) có cảnh báo dung lượng trước khi tải.

## 7. Rủi ro chính

| Rủi ro | Ảnh hưởng | Giảm thiểu |
|---|---|---|
| Training trong trình duyệt chậm | Trải nghiệm tệ, người học bỏ dở | Dataset nhỏ, chạy Web Worker, WebGPU khi có, mô hình pretrained + chỉ fine-tune lớp cuối |
| Mô hình LLM/ảnh tải nặng (100 MB–1 GB) | Tốn băng thông, chậm | Tải theo yêu cầu, cache IndexedDB, hiển thị dung lượng, có bản tiny |
| Phạm vi quá rộng | Không bao giờ xong | Roadmap theo phase, MVP chỉ 3 chương đầu |
| WebGPU chưa hỗ trợ đều | Lab LLM không chạy trên Safari/Firefox cũ | Fallback WASM, ghi rõ yêu cầu trình duyệt |
