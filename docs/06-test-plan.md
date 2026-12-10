# 06 — Test Plan

## 1. Phạm vi

| Mức | Công cụ | Đối tượng |
|---|---|---|
| Unit | Vitest | `core/` (tensor, autograd, optimizer, thuật toán, metrics), evaluator thử thách, store |
| Đối chiếu số (golden) | Vitest + fixture JSON sinh từ Python | So `core/` với scikit-learn / NumPy / PyTorch |
| Lab balance | Vitest (Node, TF.js backend CPU) | Mọi `solution` đạt thử thách; mọi `naive` không đạt |
| Component | Storybook + Vitest browser | Component viz, playground controls |
| E2E | Playwright (Chromium, WebKit, Firefox) | Luồng chính UC-01..04 |
| Hiệu năng | Playwright + Lighthouse CI | NFR-01..03 |
| A11y | Storybook addon-a11y, axe trong Playwright | NFR-07 |

## 2. Test case trọng yếu

| ID | Mô tả | Kỳ vọng |
|---|---|---|
| TC-CORE-01 | Autograd: gradient của f(x)=x³+2x tại x=2 | = 14 (sai số 1e-6) |
| TC-CORE-02 | Gradient check số học cho MLP 2-4-1 | Sai lệch tương đối < 1e-4 |
| TC-CORE-03 | Logistic regression trên Iris 2 lớp so với sklearn | Hệ số lệch < 1e-2 |
| TC-CORE-04 | k-Means với seed cố định | Centroid giống fixture |
| TC-CORE-05 | Metrics: precision/recall/F1/AUC | Khớp sklearn |
| TC-LAB-ALL | Lặp mọi `LabDefinition` | `solution` ≥ 1 sao, `naive` 0 sao, train < 60 s (CPU CI: < 180 s) |
| TC-CODE-01 | Mọi lab có `code`: chạy notebook xuất ra (CPython + NumPy) với `solution` | Đạt mọi test |
| TC-CODE-02 | Chạy notebook với `starter` | Không đạt test nào |
| TC-CODE-03 | Notebook PyTorch của lab 13.3 (float32 và int8) | Mô hình PyTorch dự đoán khớp trình duyệt (sai số ≤ 1e-4) |
| TC-CODE-04 | Notebook PyTorch huấn luyện từ cấu hình playground, mọi dataset/optimizer/regularization | Chạy hết, in độ chính xác |
| TC-PIPE-01 | Pipeline Builder: điền thiếu + one-hot + chuẩn hoá so với dữ liệu thô | Độ chính xác cao hơn rõ rệt; notebook scikit-learn là Python hợp lệ |
| TC-DEPLOY-01 | Build `out/` với `basePath`, mở bằng static server dưới đường dẫn con | Mọi trang, asset, deep link `/learn/...` hoạt động |
| TC-DET-01 | Chạy 2 lần cùng seed | Lịch sử loss giống hệt |
| TC-E2E-01 | Làm lab 3.1 từ đầu đến 1 sao | Tiến độ lưu, reload vẫn còn |
| TC-E2E-02 | Đổi ngôn ngữ vi ↔ en trong lab | Nội dung và cấu hình giữ nguyên |
| TC-E2E-03 | Webcam lab với camera giả (Chromium `--use-fake-device-for-media-stream`) | Train được 2 lớp |
| TC-E2E-04 | Không có WebGPU | Fallback, banner hiển thị |
| TC-E2E-05 | Xuất/nhập tiến độ JSON | Khôi phục đúng |
| TC-PERF-01 | NN 2D đang train | ≥ 30 FPS, main thread không có long task > 200 ms |

## 3. Tiêu chí hoàn thành (Definition of Done) của một lab

- [ ] `lab.ts` hợp lệ schema, có `solution` và ≥ 1 `naive`
- [ ] Nội dung vi + en, có glossary link
- [ ] TC-LAB-ALL pass
- [ ] Storybook story cho playground cấu hình của lab
- [ ] Tự chơi thử: hiểu được trong ≤ 25 phút, không cần đọc tài liệu ngoài
- [ ] Ghi license dataset/mô hình
