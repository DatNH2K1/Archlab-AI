# 05 — UI/UX Spec

## 1. Sitemap

```
/                       Trang chủ: giới thiệu, tiếp tục lab dở, bản đồ lộ trình
/learn                  Bản đồ chapter (dạng skill tree), % hoàn thành
/learn/[ch]/[lab]       Lab: Giải thích | Thực hành | Thử thách
/play                   Danh sách playground theo modality
/play/nn                Neural Net 2D
/play/ml                Classical ML
/play/timeseries        Chuỗi thời gian
/play/vision            Ảnh / CNN
/play/audio             Âm thanh
/play/video             Video / pose
/play/llm               Tokenizer · Embedding · Mini GPT · Attention · Sampling · Chat · RAG
/play/generative        AE / VAE / GAN / Diffusion
/pipeline               Pipeline Builder (ghép bước, xuất notebook scikit-learn)
/data                   Data Lab
/experiments            Lịch sử run, so sánh
/review                 Bài học · Câu hỏi · Flashcard · Glossary
/system                 Kiểm tra trình duyệt/thiết bị
/en/...                 Bản tiếng Anh
```

## 2. Layout Lab (desktop ≥ 1280 px)

```
┌─────────────────────────────────────────────────────────────────────────┐
│ ◀ Ch3 · Lab 3.5 Overfitting & Regularization      ★☆☆   [Gợi ý] [Lời giải]│
├───────────────┬──────────────────────────────────────┬──────────────────┤
│ DATA          │  NETWORK / MODEL VIEW                │ OUTPUT           │
│ dataset ▾     │  (x1)─┐                              │ ┌──────────────┐ │
│ noise ━━○━    │  (x2)─┼─[ ]─[ ]─┐                    │ │ decision     │ │
│ train% ━○━━   │  (x²)─┘ [ ] [ ] ├─► ŷ                │ │ boundary     │ │
│ batch ▾       │        + layer  - layer              │ └──────────────┘ │
│ FEATURES      │                                      │ loss ╲__ train   │
│ ☑ x1 ☑ x2 ...│                                      │      ╲_/ test    │
├───────────────┴──────────────────────────────────────┴──────────────────┤
│ ▶ ⏸ ⏭  epoch 0124 │ lr 0.03 ▾ │ act ReLU ▾ │ reg L2 ▾ 0.001 │ opt Adam ▾ │
├─────────────────────────────────────────────────────────────────────────┤
│ THỬ THÁCH:  ✔ test loss ≤ 0.15   ✘ params ≤ 30 (hiện 42)   ✘ epochs ≤ 200 │
└─────────────────────────────────────────────────────────────────────────┘
```

- Panel Giải thích là drawer bên trái, đóng/mở được; lần đầu vào lab mở sẵn.
- Tham số bị khoá trong lab hiển thị icon ổ khoá và tooltip lý do.
- Kết thúc run: modal kết quả (sao đạt được, so với run tốt nhất, giải thích ngắn "vì sao").

## 3. Thành phần visualize dùng chung

| Component | Dùng ở |
|---|---|
| `LossCurve` (nhiều series, log scale) | Mọi lab training |
| `DecisionBoundary` (canvas heatmap + scatter) | NN 2D, ML classic |
| `NetworkGraph` (neuron, cạnh theo trọng số, thumbnail) | NN 2D |
| `LossSurface3D` + `Contour` + đường đi optimizer | Ch1 |
| `ConfusionMatrix`, `ROCCurve`, `PRCurve` | Metrics |
| `TreeView` | Decision tree |
| `ForecastChart` (actual, dự đoán, dải tin cậy) | Time series |
| `ImageGrid`, `FeatureMapGrid`, `KernelEditor`, `GradCamOverlay` | Vision |
| `Waveform`, `Spectrogram`, `MFCCView` | Audio |
| `PoseOverlay` (video + keypoint) | Video |
| `TokenView` (token màu + id) | LLM |
| `EmbeddingProjector` (2D/3D, hover, tìm láng giềng) | NLP, Data Lab, transfer learning |
| `AttentionHeatmap` (chọn layer/head) | LLM |
| `TokenProbBar` (top-k xác suất token kế) | Sampling |
| `LatentExplorer` | VAE |
| `RunCompare` | Experiments |

## 4. Nguyên tắc thiết kế

1. **Thấy ngay hậu quả**: mọi thay đổi tham số cập nhật visualization ≤ 100 ms (hoặc hiển thị "cần train lại").
2. **Một màu một ý nghĩa** xuyên suốt: cam = lớp âm / trọng số âm, xanh = lớp dương / trọng số dương (giống TF Playground); đỏ = test, xanh lá = train.
3. **Progressive disclosure**: tham số nâng cao gom vào "Nâng cao", mặc định ẩn.
4. **Tooltip giải thích** cho mọi tham số (định nghĩa + ảnh hưởng thường gặp), liên kết glossary.
5. **Không chặn người học**: lỗi cấu hình (shape sai, NaN) có thông báo nguyên nhân + cách sửa.
6. Ngôn ngữ: tiếng Việt tự nhiên, giữ thuật ngữ tiếng Anh trong ngoặc ở lần đầu: "tốc độ học (learning rate)".

## 5. Responsive

| Breakpoint | Hành vi |
|---|---|
| ≥ 1280 | 3 cột như trên |
| 768–1279 | Data + Output gộp tab, Model view ở giữa |
| < 768 | Tab: Mô hình / Kết quả / Tham số; lab nặng hiển thị khuyến nghị desktop |

## 6. Trạng thái đặc biệt

- **Đang tải mô hình**: thanh tiến độ MB, nút huỷ, ghi chú "chỉ tải một lần".
- **Không có WebGPU**: banner vàng, tự chuyển WebGL/WASM, ước tính chậm hơn.
- **Quyền camera/micro bị từ chối**: hướng dẫn bật lại + dùng ảnh/âm thanh mẫu thay thế.
- **Tab ẩn**: tự pause training để tiết kiệm pin (có tuỳ chọn tắt).
