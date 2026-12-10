# 04 — Curriculum: Lộ trình chapter và lab

Mỗi lab: **giải thích ngắn → thực hành → thử thách (1–3 sao) → 2–3 câu hỏi**. Thời lượng mục tiêu 10–25 phút/lab. Phase cho biết lab thuộc đợt phát triển nào ([07-roadmap.md](07-roadmap.md)).

## Chapter 0 — Nền tảng toán & dữ liệu (Phase 1)

| Lab | Nội dung | Playground | Thử thách mẫu |
|---|---|---|---|
| 0.1 Vector, ma trận, phép nhân | Trực quan phép biến đổi tuyến tính trên lưới 2D | Matrix transform | Biến hình vuông thành hình cho trước |
| 0.2 Đạo hàm & gradient | Độ dốc, đạo hàm riêng, mũi tên gradient trên contour | Function explorer | Tìm cực tiểu bằng tay trong ≤ 10 bước |
| 0.3 Xác suất & phân phối | Gaussian, Bernoulli, lấy mẫu, định lý giới hạn trung tâm | Distribution sim | — |
| 0.4 Khám phá dữ liệu | Histogram, scatter, correlation trên Titanic | Data Lab | Tìm 3 feature tương quan nhất với nhãn |

## Chapter 1 — Học máy là gì: hồi quy (Phase 1)

| Lab | Nội dung | Playground | Thử thách |
|---|---|---|---|
| 1.1 Linear regression | Đường thẳng khớp điểm, MSE, kéo điểm thấy đường đổi | ML classic | MSE ≤ ngưỡng chỉ bằng chỉnh tay w, b |
| 1.2 Gradient descent | Đường đi trên mặt loss, learning rate quá nhỏ/quá lớn | Loss surface 3D | Hội tụ trong ≤ 50 bước |
| 1.3 SGD, Momentum, Adam | So sánh optimizer trên Rosenbrock, saddle point | Loss surface | Chọn optimizer + lr hội tụ ≤ 100 bước |
| 1.4 Polynomial & feature engineering | Bậc đa thức, underfit/overfit | ML classic | R² test ≥ 0.9 với bậc nhỏ nhất |
| 1.5 Bias–variance & train/val/test | Đường cong học, split dữ liệu | ML classic | Chọn độ phức tạp tối ưu |

## Chapter 2 — Phân loại (Phase 1)

| Lab | Nội dung | Playground | Thử thách |
|---|---|---|---|
| 2.1 Logistic regression | Sigmoid, cross-entropy, ranh giới tuyến tính | NN 2D (0 hidden) | Acc ≥ 95% dataset gaussian |
| 2.2 Metrics | Confusion matrix, precision/recall, ROC, chỉnh ngưỡng | Metrics | Recall ≥ 0.9 giữ precision ≥ 0.7 (bài toán y tế) |
| 2.3 k-NN | Ảnh hưởng k, khoảng cách, scaling | ML classic | Chọn k tốt nhất qua CV |
| 2.4 Decision Tree & Random Forest | Gini/entropy, độ sâu, ensemble | ML classic | Acc ≥ 90% với depth ≤ 4 |
| 2.5 SVM | Margin, kernel RBF, C, gamma | ML classic | Tách moons với ≤ 20 support vector |
| 2.6 Dữ liệu mất cân bằng | 95/5, class weight, resampling | ML classic | F1 lớp hiếm ≥ 0.7 |

## Chapter 3 — Neural network (Phase 1, giống TF Playground)

| Lab | Nội dung | Thử thách |
|---|---|---|
| 3.1 Perceptron & XOR | Vì sao 1 lớp không giải được XOR | Giải XOR với ít neuron nhất |
| 3.2 Hidden layer & activation | ReLU vs tanh vs sigmoid | Giải circle không dùng feature x² |
| 3.3 Backpropagation từng bước | Animation forward/backward, chain rule | Dự đoán dấu gradient trước khi xem |
| 3.4 Spiral | Độ sâu vs độ rộng | Test loss ≤ 0.1 với ≤ 3 layer |
| 3.5 Overfitting & regularization | L1/L2, dropout, early stopping, noise | Twist: chỉ 10% dữ liệu train |
| 3.6 Khởi tạo & chuẩn hoá | Xavier/He, vanishing gradient, BatchNorm | Train mạng 6 layer sigmoid hội tụ |
| 3.7 Hyperparameter tuning | Grid/random search, so sánh run | Tìm cấu hình đạt 3 sao trong ≤ 10 run |

## Chapter 4 — Unsupervised (Phase 2)

| Lab | Nội dung | Thử thách |
|---|---|---|
| 4.1 k-Means | Từng vòng lặp, elbow, khởi tạo | Chọn k đúng cho dữ liệu ẩn |
| 4.2 DBSCAN & phân cụm phi lồi | eps, minPts | Phân cụm moons đúng |
| 4.3 PCA | Trục chính, phương sai giải thích | Giữ ≥ 95% phương sai với ít chiều nhất |
| 4.4 t-SNE / UMAP | Chiếu MNIST 2D, perplexity | — (khám phá) |
| 4.5 Anomaly detection | Isolation Forest / autoencoder | Bắt ≥ 80% bất thường |

## Chapter 5 — Chuỗi thời gian & dự đoán (Phase 2)

| Lab | Nội dung | Thử thách |
|---|---|---|
| 5.1 Phân rã chuỗi | Trend, mùa vụ, residual | — |
| 5.2 Baseline | Naive, moving average, exponential smoothing | Đánh bại naive baseline |
| 5.3 Cửa sổ trượt + MLP | Biến chuỗi thành bài toán supervised, data leakage | MAE ≤ ngưỡng, không leak |
| 5.4 RNN / LSTM / GRU | Trạng thái ẩn, dự đoán nhiều bước | Dự báo 30 bước bán hàng |
| 5.5 Dự đoán có khoảng tin cậy | Quantile loss, đánh giá backtest | Coverage 80% ± 5% |

## Chapter 6 — Computer Vision (Phase 2)

| Lab | Nội dung | Thử thách |
|---|---|---|
| 6.1 Ảnh là ma trận số | Pixel, kênh màu, chuẩn hoá | — |
| 6.2 Convolution & pooling | Kernel tự vẽ: edge, blur, sharpen | Thiết kế kernel phát hiện cạnh dọc |
| 6.3 CNN trên MNIST | Vẽ số để test, feature map | Acc ≥ 98% với ≤ 20k tham số |
| 6.4 Fashion-MNIST & augmentation | Augment, dropout | Acc ≥ 90% |
| 6.5 Model nhìn thấy gì | Filter, Grad-CAM | Tìm ảnh khiến mô hình đoán sai |
| 6.6 Transfer learning với webcam | MobileNet + head mới | 3 lớp, acc ≥ 90% với ≤ 30 ảnh/lớp |
| 6.7 Object detection | Bounding box, IoU, NMS (pretrained) | Chỉnh ngưỡng NMS hợp lý |
| 6.8 Adversarial | FGSM | Lừa mô hình với ε nhỏ nhất (Phase 4) |

## Chapter 7 — Âm thanh (Phase 3)

| Lab | Nội dung | Thử thách |
|---|---|---|
| 7.1 Sóng âm & lấy mẫu | Waveform, sampling rate, aliasing | — |
| 7.2 FFT & spectrogram | Miền tần số, MFCC | Nhận dạng nốt nhạc từ spectrogram |
| 7.3 Phân loại âm thanh | Transfer learning Speech Commands, thu âm của chính mình | 3 từ khoá, acc ≥ 85% |
| 7.4 Speech-to-text | Whisper tiny, encoder-decoder, token timestamp | — |

## Chapter 8 — Video & tư thế (Phase 3)

| Lab | Nội dung | Thử thách |
|---|---|---|
| 8.1 Video = chuỗi frame | FPS, khác biệt frame, motion | — |
| 8.2 Pose estimation | MoveNet keypoints, góc khớp | — |
| 8.3 Phân loại động tác | Đặc trưng từ keypoint theo thời gian | Nhận squat đúng/sai ≥ 85% |
| 8.4 Hand gesture | Hand landmarks + k-NN | Điều khiển slider bằng tay |

## Chapter 9 — NLP nền tảng (Phase 3)

| Lab | Nội dung | Thử thách |
|---|---|---|
| 9.1 Tokenization *(Phase 2)* | Char/word/BPE, tiếng Việt tốn token thế nào | Dự đoán số token |
| 9.2 Bag-of-words & TF-IDF | Phân loại spam | F1 ≥ 0.9 |
| 9.3 Word embeddings | Không gian vector, phép tính tương tự | Tìm 3 cặp quan hệ tương tự |
| 9.4 RNN cho văn bản | Sinh văn bản char-level, giới hạn ngữ cảnh | — |
| 9.5 Sentiment với Transformer nhỏ | DistilBERT pretrained vs train từ đầu | — |

## Chapter 10 — Transformer & LLM (Phase 4)

| Lab | Nội dung | Thử thách |
|---|---|---|
| 10.1 Attention *(Phase 2)* | Q, K, V, softmax, heatmap | Dự đoán token nào được chú ý |
| 10.2 Kiến trúc Transformer | Multi-head, positional encoding, residual, layer norm (theo kiểu LLM Visualization) | — |
| 10.3 Train mini GPT | Char-level trên văn bản tiếng Việt public domain | Perplexity ≤ ngưỡng |
| 10.4 Sampling | Temperature, top-k, top-p, beam | Sinh câu đúng định dạng yêu cầu |
| 10.5 Scaling | Tham số vs dữ liệu vs compute (đồ thị scaling law từ các run nhỏ) | — |
| 10.6 Prompting | Zero/few-shot, chain-of-thought trên LLM nhỏ chạy WebGPU | Đạt ≥ 4/5 câu test bằng prompt |
| 10.7 Fine-tuning | Full fine-tune vs freeze, catastrophic forgetting | Fine-tune mini GPT sang phong cách mới |
| 10.8 LoRA & PEFT | Ma trận hạng thấp, số tham số train, rank r | Đạt chất lượng gần full fine-tune với ≤ 5% tham số |
| 10.9 Embeddings & RAG | Chunking, vector search, rerank | Trả lời đúng ≥ 4/5 câu hỏi về tài liệu |
| 10.10 Quantization | fp32/fp16/int8/int4, dung lượng vs chất lượng | — |
| 10.11 Alignment | SFT, RLHF, DPO (trực quan hoá, không train thật) | Quiz |

## Chapter 11 — Generative (Phase 4)

| Lab | Nội dung |
|---|---|
| 11.1 Autoencoder | Nén/giải nén MNIST, latent 2D |
| 11.2 VAE | Kéo trong latent space, nội suy |
| 11.3 GAN | Generator vs discriminator trên 2D rồi MNIST, mode collapse |
| 11.4 Diffusion | Forward/reverse noise trên 2D, schedule |

## Chapter 12 — Reinforcement Learning (Phase 5, tuỳ chọn)

| Lab | Nội dung |
|---|---|
| 12.1 Bandit | Explore vs exploit |
| 12.2 Q-learning gridworld | Q-table, γ, ε |
| 12.3 Policy gradient CartPole | Reward curve |

## Chapter 13 — MLOps cơ bản (Phase 5)

| Lab | Nội dung |
|---|---|
| 13.1 Theo dõi thí nghiệm | Run, so sánh, tái lập (seed) |
| 13.2 Data drift | Phân phối thay đổi, mô hình xuống cấp |
| 13.3 Xuất mô hình | Chọn kích thước và độ chính xác số (float32/16, int8), tải notebook PyTorch dựng lại mô hình từ trọng số đã xuất, kiểm tra khớp, lưu `.pt`/ONNX |

**Tổng**: ~70 lab. MVP (Phase 1) = Chapter 0–3 (~22 lab).
