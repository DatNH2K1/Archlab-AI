# 07 — Roadmap & kế hoạch

Ước lượng cho 1 người làm part-time (~10 giờ/tuần). Có thể rút ngắn nhiều nếu dùng Claude Code viết phần lớn code như dự án trước.

| Phase | Nội dung | Kết quả | Ước lượng |
|---|---|---|---|
| **0 — Khởi tạo & spike** | Boilerplate từ ArchLab SAA, static export + workflow deploy GitHub Pages, spike Pyodide, `core/` tensor + autograd mini, Web Worker + Comlink, spike TF.js WebGPU, schema `LabDefinition`, test lab balance | Khung chạy được 1 lab giả | 1–2 tuần |
| **1 — MVP: Nền tảng** | Ch0–3 (~22 lab), playground NN 2D + ML classic + loss surface, Data Lab cơ bản, metrics, tiến độ, i18n, glossary, **bài tập Python** cho ~8 lab cốt lõi (linear regression, gradient descent, logistic, k-NN, decision tree, MLP forward/backward, optimizer) | Học được từ hồi quy tới MLP; deploy công khai | 4–6 tuần |
| **2 — Dữ liệu thật** | Ch4–6: unsupervised, time series, CNN, transfer learning webcam; lab 9.1 Tokenization + 10.1 Attention (đưa lên sớm theo Q3); Experiments (so sánh run) | Đủ bảng, dự đoán, ảnh | 4–6 tuần |
| **3 — Đa phương tiện** | Ch7–9: audio, video/pose, NLP nền tảng | Đủ âm thanh, video, văn bản | 3–5 tuần |
| **4 — LLM & Generative** | Ch10–11: attention, mini GPT, sampling, LLM WebGPU, fine-tune, LoRA, RAG, quantization; AE/VAE/GAN/diffusion | Phần "hot" nhất | 5–8 tuần |
| **5 — Mở rộng** | Pipeline Builder, Ch12 RL, Ch13 MLOps, quiz ≥ 150 câu, flashcard, PWA, xuất notebook PyTorch (`.ipynb`) | Hoàn chỉnh v1 | 4–6 tuần |

## Trạng thái (2026-12-10)

- Phase 0–2: xong.
- Phase 3: xong (Ch7: 4 lab, Ch8: 4 lab, Ch9: 5 lab). Các lab dùng camera/micro (7.3, 7.4, 8.2, 8.4) chỉ được kiểm tra tự động phần cấu hình; cần thử tay với thiết bị thật.
- Phase 4 xong: Ch10 (10.1–10.11) và Ch11 (11.1–11.4). Đạt mốc M3 (v1.0).
- Phase 5 xong: Ch12 RL xong (12.1 Bandit, 12.2 Q-learning gridworld, 12.3 Policy gradient CartPole). Trang Ôn tập xong: 160 câu hỏi tình huống (luyện từng câu / đề 20 câu), 157 thẻ ghi nhớ lặp lại ngắt quãng (Leitner). PWA xong: manifest + service worker cache trang và dữ liệu đã mở (chỉ bật ở bản build). Đã bổ sung 3 yêu cầu M còn thiếu: gợi ý theo cấp + lời giải mẫu (FR-L-05), công thức KaTeX trong phần giải thích (FR-R-01), xuất/nhập bản sao lưu tiến độ (FR-S-02). Đã gỡ Code mode chạy Python trong trình duyệt (Pyodide + CodeMirror) cho nhẹ; 8 bài tập Python nay tải về dạng Jupyter Notebook (`.ipynb`). Ch13 MLOps xong (13.1 Theo dõi thí nghiệm, 13.2 Trôi dữ liệu, 13.3 Xuất mô hình). Xuất notebook PyTorch xong: lab 13.3 (dựng lại mô hình từ trọng số đã xuất, kiểm tra khớp, lưu `.pt`/ONNX) và trang Thực hành mạng nơ-ron (notebook huấn luyện cùng cấu hình). Pipeline Builder xong ở `/pipeline`: ghép bước tiền xử lý dữ liệu bảng với mô hình, xuất notebook scikit-learn. Tổng 74 lab.

## Milestone

- **M1** (cuối Phase 1): bản public đầu tiên, tự học xong Ch0–3.
- **M2** (cuối Phase 3): đủ mọi modality trừ LLM/generative.
- **M3** (cuối Phase 4): v1.0.

## Backlog ý tưởng (sau v1)

- Pipeline Builder dạng kéo-thả lớp mạng (Dense, Conv2D, LSTM…) có kiểm tra shape, như bản mô tả ban đầu.
- Nút "Mở trong Colab" cho notebook của lab (cần nơi host file `.ipynb` công khai).
- Leaderboard thử thách (cần backend → ngoài phạm vi hiện tại).
