# 02 — SRS: Software Requirements Specification

Theo khung IEEE 830 / ISO/IEC/IEEE 29148, rút gọn cho dự án cá nhân.

## 1. Giới thiệu

### 1.1 Mục đích
Đặc tả yêu cầu cho ArchLab AI: web app học AI/ML bằng mô phỏng tương tác chạy trong trình duyệt. Tài liệu dùng để review phạm vi trước khi thiết kế chi tiết và code.

### 1.2 Phạm vi
Xem [01-vision.md](01-vision.md). Hệ thống gồm: Learn (lộ trình lab), Playground (sandbox theo modality), Pipeline Builder (kéo-thả), Data Lab (khám phá dữ liệu), Ôn tập (bài học/quiz/flashcard).

### 1.3 Thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| Lab | Một bài thực hành có giải thích, playground và thử thách |
| Chapter | Nhóm lab theo chủ đề |
| Challenge | Điều kiện đạt của lab (metric, giới hạn tham số, thời gian…) |
| Playground | Sandbox tự do cho một loại mô hình/modality |
| Pipeline | Đồ thị khối dataset → model → training → evaluation |
| Run | Một lần training với cấu hình cụ thể |
| Backend tính toán | WebGPU / WebGL / WASM / CPU dùng cho tensor |
| Fine-tune | Huấn luyện tiếp mô hình đã train sẵn trên dữ liệu mới |
| LoRA | Low-Rank Adaptation, fine-tune bằng ma trận hạng thấp |

### 1.4 Tham chiếu
- TensorFlow Playground — https://playground.tensorflow.org/
- nn-playground — https://debilla.github.io/nn-playground/
- ArchLab SAA-C03 — https://github.com/DatNH2K1/Archlab-SAA-C03
- CNN Explainer, Transformer Explainer (Polo Club, Georgia Tech), Teachable Machine (Google), LLM Visualization (bbycroft.net/llm)

## 2. Mô tả tổng quan

### 2.1 Bối cảnh sản phẩm
Ứng dụng web tĩnh (static export), không backend. Toàn bộ tính toán chạy phía client. Tiến độ, dataset người dùng và mô hình đã train lưu ở localStorage/IndexedDB.

### 2.2 Lớp người dùng
P1 Dev chuyển ngành (chính), P2 Sinh viên, P3 Người không code (xem Vision §4).

### 2.3 Môi trường vận hành
- Trình duyệt: Chrome/Edge ≥ 120 (đầy đủ, có WebGPU), Firefox/Safari bản mới nhất (không đảm bảo lab cần WebGPU).
- Thiết bị: laptop/desktop là chính; mobile/tablet chỉ cần xem và chạy lab nhẹ.
- Quyền thiết bị tuỳ chọn: webcam (lab ảnh/video/pose), micro (lab âm thanh).

### 2.4 Ràng buộc
- C1: Không có server suy luận; mọi mô hình chạy client.
- C2: Mỗi lab mặc định training < 60 s trên máy tham chiếu (MacBook Air M1 / laptop i5 + iGPU).
- C3: Song ngữ Việt (mặc định) / Anh.
- C4: Dataset và mô hình đóng gói phải có license cho phép tái phân phối.
- C5: Dự án cá nhân, 1 người phát triển; ưu tiên công cụ ít bảo trì.

### 2.5 Giả định
- Người học có kiến thức toán phổ thông; phần đại số tuyến tính/xác suất cần thiết sẽ có lab nhập môn.
- Hosting tĩnh (Vercel / GitHub Pages / Cloudflare Pages) đủ dùng.

## 3. Yêu cầu chức năng

Mức ưu tiên: **M** = Must (MVP), **S** = Should (v1), **C** = Could (sau v1).

### 3.1 Learn — Lộ trình

| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-L-01 | Hiển thị danh sách chapter và lab theo thứ tự, có trạng thái: chưa làm / đang làm / đạt / đạt 3 sao | M |
| FR-L-02 | Mỗi lab có 3 phần: **Giải thích** (markdown + công thức KaTeX + hình động), **Thực hành** (playground nhúng với cấu hình khởi tạo), **Thử thách** | M |
| FR-L-03 | Thử thách có điều kiện đo tự động (ví dụ `test_accuracy ≥ 0.9`, `params ≤ 50`, `epochs ≤ 100`), chấm ngay khi run kết thúc | M |
| FR-L-04 | Chấm sao: 1 sao đạt mục tiêu, 2 sao đạt mục tiêu phụ (gọn hơn/nhanh hơn), 3 sao đạt mục tiêu khó | S |
| FR-L-05 | Gợi ý theo cấp (hint 1 → hint 2 → lời giải mẫu), dùng lời giải mẫu như ArchLab SAA | M |
| FR-L-06 | Twist/biến cố: dữ liệu nhiễu, mất cân bằng lớp, data drift, learning rate quá lớn… buộc người học xử lý | S |
| FR-L-07 | Mở khoá tuần tự nhưng cho phép bỏ qua (không khoá cứng) | S |
| FR-L-08 | Câu hỏi kiểm tra nhanh (2–3 câu) cuối mỗi lab | S |

### 3.2 Playground — Sandbox theo modality

#### 3.2.1 Neural Net 2D (tương tự TF Playground)
| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-P-NN-01 | Dataset 2D: circle, XOR, gaussian, spiral, moons; chỉnh noise, tỉ lệ train/test, cho phép vẽ điểm bằng chuột | M |
| FR-P-NN-02 | Feature: x1, x2, x1², x2², x1·x2, sin(x1), sin(x2) bật/tắt | M |
| FR-P-NN-03 | Thêm/bớt hidden layer (0–6) và neuron mỗi layer (1–8) | M |
| FR-P-NN-04 | Tham số: learning rate, activation (ReLU, tanh, sigmoid, linear, GELU), regularization (none, L1, L2) + rate, batch size, optimizer (SGD, Momentum, Adam) | M |
| FR-P-NN-05 | Bài toán: classification, regression | M |
| FR-P-NN-06 | Visualize: decision boundary dạng heatmap, đầu ra từng neuron (thumbnail), độ dày/màu cạnh theo trọng số, đường loss train/test theo epoch | M |
| FR-P-NN-07 | Điều khiển: play/pause, step 1 epoch, reset, tốc độ | M |
| FR-P-NN-08 | Xem gradient chảy ngược (backprop animation) cho từng bước | S |
| FR-P-NN-09 | Chia sẻ cấu hình qua URL hash | S |

#### 3.2.2 Classical ML & dữ liệu bảng
| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-P-ML-01 | Thuật toán: Linear/Polynomial Regression, Logistic Regression, k-NN, Naive Bayes, Decision Tree, Random Forest, Gradient Boosting, SVM (linear/RBF), k-Means, DBSCAN, PCA | M (5 đầu), S (còn lại) |
| FR-P-ML-02 | Visualize gradient descent trên mặt loss 2D/3D (contour + đường đi), so sánh optimizer | M |
| FR-P-ML-03 | Visualize cây quyết định (cấu trúc cây + vùng chia), k-Means từng vòng lặp, SVM margin + support vector | S |
| FR-P-ML-04 | Bias–variance: slider độ phức tạp, đường train vs validation error | M |
| FR-P-ML-05 | Metrics: confusion matrix, precision/recall/F1, ROC/AUC, PR curve, MSE/MAE/R², slider ngưỡng phân loại | M |
| FR-P-ML-06 | Cross-validation k-fold, grid/random search hyperparameter với bảng kết quả | S |

#### 3.2.3 Chuỗi thời gian & dự đoán (forecasting)
| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-P-TS-01 | Dataset: sin + nhiễu, bán hàng theo mùa, giá cổ phiếu mẫu, nhiệt độ | M |
| FR-P-TS-02 | Phân rã trend / seasonality / residual, ACF/PACF | S |
| FR-P-TS-03 | Mô hình: moving average, exponential smoothing, AR, MLP cửa sổ trượt, RNN/LSTM/GRU, Transformer nhỏ | M (MA, MLP, LSTM), S (còn lại) |
| FR-P-TS-04 | Biểu đồ dự đoán với khoảng tin cậy, so sánh actual vs predicted, chọn horizon | M |
| FR-P-TS-05 | Visualize trạng thái ẩn/cổng của LSTM theo thời gian | C |

#### 3.2.4 Ảnh (Computer Vision)
| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-P-CV-01 | Convolution playground: chọn/tự vẽ kernel 3×3, xem ảnh sau conv, stride, padding, pooling | M |
| FR-P-CV-02 | Train CNN nhỏ trên MNIST / Fashion-MNIST / CIFAR-10 subset, vẽ số bằng chuột để test | M |
| FR-P-CV-03 | Xem feature map từng layer, filter đã học, saliency map / Grad-CAM | S |
| FR-P-CV-04 | Transfer learning: MobileNet pretrained + train lớp cuối trên ảnh webcam/upload của người học (kiểu Teachable Machine nhưng mở hộp đen) | M |
| FR-P-CV-05 | Data augmentation: flip, rotate, crop, color jitter, xem trước và so sánh accuracy có/không | S |
| FR-P-CV-06 | Object detection (pretrained COCO-SSD/YOLO nhẹ) và segmentation demo với giải thích bounding box, IoU, NMS | S |
| FR-P-CV-07 | Adversarial example: thêm nhiễu FGSM khiến mô hình đoán sai | C |

#### 3.2.5 Âm thanh
| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-P-AU-01 | Ghi âm từ micro hoặc tải file; hiển thị waveform, FFT, spectrogram, MFCC realtime | M |
| FR-P-AU-02 | Train phân loại âm thanh ngắn (từ khoá, tiếng vỗ tay…) bằng transfer learning (YAMNet / Speech Commands) | M |
| FR-P-AU-03 | Speech-to-text bằng Whisper tiny (Transformers.js), hiển thị token và timestamp | S |
| FR-P-AU-04 | Text-to-speech nhỏ / sinh âm thanh đơn giản; minh hoạ sampling rate, aliasing | C |

#### 3.2.6 Video & tư thế
| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-P-VD-01 | Webcam realtime: pose estimation (MoveNet), hand landmarks, face mesh; vẽ keypoint | S |
| FR-P-VD-02 | Train phân loại hành động từ chuỗi keypoint (ví dụ squat đúng/sai) | S |
| FR-P-VD-03 | Giải thích video = chuỗi frame, optical flow đơn giản, object tracking | C |

#### 3.2.7 Văn bản & LLM
| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-P-LLM-01 | Tokenizer playground: nhập văn bản, xem token (BPE), id, so sánh tokenizer, đặc biệt với tiếng Việt | M |
| FR-P-LLM-02 | Word embeddings: chiếu 2D/3D (PCA/UMAP), phép tính vector (king − man + woman), tìm láng giềng gần | M |
| FR-P-LLM-03 | Mini GPT: train char-level transformer nhỏ (≤ 1M tham số) trên văn bản người dùng chọn (ví dụ thơ, truyện Kiều public domain), xem loss và mẫu sinh ra theo epoch | M |
| FR-P-LLM-04 | Attention visualizer: heatmap attention từng head/layer, xem Q/K/V | M |
| FR-P-LLM-05 | Sampling playground: temperature, top-k, top-p, xem phân phối xác suất token tiếp theo | M |
| FR-P-LLM-06 | Chạy LLM nhỏ pretrained (~0.5–1B, WebGPU, ví dụ Qwen/SmolLM/Gemma bản nhỏ) để chat, so sánh prompt | S |
| FR-P-LLM-07 | Fine-tuning: so sánh base vs fine-tuned; LoRA trực quan (ma trận A·B, số tham số được train); fine-tune thật trên mô hình nhỏ/đồ chơi | S |
| FR-P-LLM-08 | RAG demo: chia đoạn tài liệu, embedding, tìm kiếm vector, ghép context vào prompt, hiển thị từng bước | S |
| FR-P-LLM-09 | Phân loại cảm xúc / NER bằng mô hình nhỏ (DistilBERT) | S |
| FR-P-LLM-10 | Giải thích RLHF/DPO, quantization (fp32 → int8 → int4, so sánh dung lượng/chất lượng) | C |

#### 3.2.8 Generative & khác
| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-P-GEN-01 | Autoencoder / VAE trên MNIST: kéo thả trong latent space 2D để sinh ảnh | S |
| FR-P-GEN-02 | GAN nhỏ trên dữ liệu 2D và MNIST, xem generator vs discriminator | C |
| FR-P-GEN-03 | Diffusion trực quan: thêm/khử nhiễu từng bước trên dữ liệu 2D | C |
| FR-P-RL-01 | Reinforcement Learning: Q-learning trên gridworld, CartPole; xem Q-table / policy | C |

### 3.3 Pipeline Builder

| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-B-01 | Board kéo-thả khối: Dataset, Split, Normalize, Augment, Layer (Dense, Conv2D, Pool, Dropout, BatchNorm, LSTM, Attention, Embedding), Loss, Optimizer, Metric | S |
| FR-B-02 | Kiểm tra hợp lệ đồ thị: shape tensor tương thích, hiển thị shape trên cạnh, báo lỗi rõ ràng | S |
| FR-B-03 | Hiển thị số tham số, ước tính bộ nhớ và thời gian | S |
| FR-B-04 | Xuất cấu hình thành code Python (PyTorch/Keras) để người học chạy tiếp trên Colab | C |
| FR-B-05 | Lưu/tải pipeline (JSON) | S |

### 3.4 Data Lab

| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-D-01 | Thư viện dataset có sẵn (Iris, Titanic, Boston/California housing, MNIST, Fashion-MNIST, CIFAR subset, Speech Commands subset, văn bản mẫu) | M |
| FR-D-02 | Import CSV, ảnh (thư mục theo nhãn), audio; lưu IndexedDB | S |
| FR-D-03 | Thống kê mô tả, missing values, histogram, box plot, scatter matrix, correlation heatmap | M |
| FR-D-04 | Giảm chiều: PCA, t-SNE, UMAP chiếu 2D/3D, tô màu theo nhãn | S |
| FR-D-05 | Tiền xử lý: chuẩn hoá, one-hot, xử lý missing, cân bằng lớp (over/under-sampling), xem trước before/after | S |

### 3.5 Training & Experiment

| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-T-01 | Training chạy trong Web Worker, UI không bị đơ; có play/pause/stop | M |
| FR-T-02 | Biểu đồ realtime: loss, metric, learning rate, gradient norm | M |
| FR-T-03 | Lịch sử run: lưu cấu hình + kết quả, so sánh 2–4 run chồng biểu đồ | S |
| FR-T-04 | Learning rate scheduler (step, cosine, warmup), early stopping | S |
| FR-T-05 | Phát hiện và cảnh báo: overfitting, loss NaN/nổ, gradient biến mất | S |
| FR-T-06 | Lưu/tải trọng số mô hình đã train (IndexedDB, tải file) | S |
| FR-T-07 | Chọn backend (auto / WebGPU / WebGL / WASM / CPU), hiển thị backend đang dùng | M |

### 3.8 Chế độ Code (Code Mode)

Mỗi lab có thể có hai chế độ: **Interactive** (chỉnh tham số) và **Code** (tự cài đặt). Người học chuyển qua lại bằng tab; tiến độ tính riêng (huy hiệu "Đã tự cài đặt").

| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-C-01 | Editor trong trình duyệt (CodeMirror 6), highlight, autocomplete cơ bản, lưu bản nháp vào IndexedDB | M |
| FR-C-02 | Chạy **Python** qua Pyodide (NumPy, pandas, scikit-learn có sẵn) trong Web Worker | M |
| FR-C-03 | Chạy **TypeScript/JavaScript** trong Web Worker sandbox, có sẵn API `core/` và TF.js | S |
| FR-C-04 | Bài tập dạng "điền hàm": khung code có sẵn, người học viết phần lõi (ví dụ `forward`, `backward`, `kmeans_step`) | M |
| FR-C-05 | Chấm tự động bằng test hiện + test ẩn; hiển thị test pass/fail, giá trị kỳ vọng vs thực tế | M |
| FR-C-06 | **Nối code với visualization**: hàm người học viết được dùng để chạy playground (ví dụ gradient descent tự viết vẽ đường đi trên mặt loss) | M |
| FR-C-07 | Gợi ý theo cấp và lời giải tham khảo (mở sau 3 lần sai hoặc khi người học chọn) | M |
| FR-C-08 | Timeout chạy (mặc định 10 s), dừng được vòng lặp vô hạn | M |
| FR-C-09 | Notebook mini nhiều cell, xuất `.ipynb` để mở tiếp trên Colab | C |
| FR-C-10 | Playground / Pipeline Builder có nút "Xem code" sinh code Python tương đương (PyTorch/Keras/sklearn) | S |

### 3.6 Ôn tập

| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-R-01 | Bài học lý thuyết dạng markdown, công thức KaTeX | M |
| FR-R-02 | Ngân hàng câu hỏi tình huống (≥ 150), luyện từng câu hoặc làm đề | S |
| FR-R-03 | Flashcard thuật ngữ (≥ 150), lặp lại ngắt quãng (spaced repetition) | S |
| FR-R-04 | Glossary Việt–Anh có liên kết từ bài học | M |

### 3.7 Hệ thống chung

| ID | Yêu cầu | Ưu tiên |
|---|---|---|
| FR-S-01 | i18n vi (mặc định, `/`) và en (`/en`) | M |
| FR-S-02 | Lưu tiến độ localStorage; xuất/nhập file backup JSON | M |
| FR-S-03 | Dark/light mode | S |
| FR-S-04 | Trang "Yêu cầu hệ thống" tự kiểm tra WebGPU, bộ nhớ, quyền camera/micro | S |
| FR-S-05 | Tìm kiếm toàn site (lab, bài học, thuật ngữ) | C |
| FR-S-06 | PWA, dùng offline các lab đã tải | C |

## 4. Yêu cầu phi chức năng

| ID | Loại | Yêu cầu |
|---|---|---|
| NFR-01 | Hiệu năng | Trang đầu LCP < 2.5 s; JS ban đầu < 250 KB gzip; thư viện ML tải lazy theo lab |
| NFR-02 | Hiệu năng | Visualize realtime ≥ 30 FPS trong khi training lab 2D |
| NFR-03 | Hiệu năng | Lab mặc định train xong < 60 s trên máy tham chiếu |
| NFR-04 | Tài nguyên | Hiển thị dung lượng tải trước mọi mô hình > 20 MB; cache để không tải lại |
| NFR-05 | Tương thích | Chrome/Edge 2 bản gần nhất đầy đủ; Firefox/Safari chạy được lab không cần WebGPU |
| NFR-06 | Khả dụng | Responsive ≥ 360 px; lab phức tạp có thông báo "nên dùng desktop" |
| NFR-07 | Truy cập | WCAG 2.1 AA: tương phản, bàn phím, mô tả text cho biểu đồ; palette an toàn cho mù màu |
| NFR-08 | Riêng tư | Dữ liệu webcam/micro/file không rời khỏi trình duyệt; ghi rõ trong UI |
| NFR-09 | Độ đúng | Thuật toán tự viết phải có unit test so với kết quả tham chiếu (scikit-learn/NumPy) trong sai số cho phép |
| NFR-10 | Bảo trì | TypeScript strict; mỗi lab là module độc lập khai báo bằng dữ liệu; thêm lab mới không sửa core |
| NFR-11 | Kiểm thử | Mọi lời giải mẫu phải đạt thử thách trong CI (như `rounds.test.ts` ở ArchLab SAA) |
| NFR-12 | Tái lập | Seed ngẫu nhiên cố định cho mỗi lab để kết quả lặp lại được |
| NFR-13 | License | Ghi nguồn và license dataset/mô hình ở trang Credits |

## 5. Yêu cầu giao diện ngoài

- **Phần cứng**: webcam, micro (tuỳ chọn, qua `getUserMedia`).
- **Phần mềm**: WebGPU / WebGL2 / WASM SIMD; IndexedDB; Web Workers; Web Audio API.
- **Tài nguyên ngoài**: CDN mô hình (Hugging Face Hub, TF Hub/Kaggle Models) — chỉ tải khi người dùng mở lab tương ứng.

## 6. Use case chính

### UC-01 Làm một lab
1. Người học mở Learn → chọn lab "Overfitting và Regularization".
2. Đọc phần giải thích (2–3 phút).
3. Playground mở với mạng quá lớn, dữ liệu ít → nhấn Train → thấy test loss tăng.
4. Bật L2, chỉnh rate, thêm dropout → Train lại.
5. Hệ thống chấm: `test_loss ≤ 0.15` → đạt 1 sao; `params ≤ 30` → 2 sao.
6. Trả lời 2 câu kiểm tra → tiến độ lưu.

**Ngoại lệ**: thiết bị không đủ tài nguyên → đề xuất giảm dataset/backend CPU.

### UC-02 Transfer learning với webcam
1. Mở lab "Transfer learning ảnh" → cấp quyền camera.
2. Tạo 3 lớp, chụp 30 ảnh mỗi lớp.
3. Hệ thống tải MobileNet (hiển thị ~ 9 MB) → trích embedding → train lớp cuối.
4. Xem embedding chiếu 2D (các lớp tách cụm), confusion matrix, dự đoán realtime.

### UC-03 Train mini GPT
1. Mở Playground LLM → chọn văn bản mẫu hoặc dán văn bản.
2. Chỉnh `n_layer`, `n_head`, `d_model`, `context_len`, lr.
3. Train; mỗi N bước hiển thị mẫu sinh ra (từ vô nghĩa → có cấu trúc) và attention heatmap.
4. Lưu checkpoint; chuyển sang Sampling playground thử temperature.

### UC-04 So sánh run
Người học chạy 3 cấu hình optimizer → mở Experiments → chồng 3 đường loss → hệ thống làm nổi bật run tốt nhất.

## 7. Phụ lục — Ma trận truy vết (rút gọn)

| Mục tiêu | Yêu cầu chính |
|---|---|
| G1 Hiểu trực giác | FR-P-NN-06/08, FR-P-ML-02/03, FR-P-CV-03, FR-P-LLM-04 |
| G2 Đủ modality | 3.2.1–3.2.8 |
| G3 Vòng đời ML | 3.4, 3.5, FR-P-ML-05/06, FR-P-LLM-07 |
| G4 Thử thách | FR-L-03..06, NFR-11, FR-C-04..06 |
| G5 Chạy trên trình duyệt | C1, FR-T-01/07, NFR-04/05 |
