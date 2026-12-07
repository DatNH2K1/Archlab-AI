# 09 — Kết quả spike Phase 0 (2026-12-07)

Đo bằng trang nội bộ `/vi/spike/` ([SpikeRunner.tsx](../src/spike/SpikeRunner.tsx)), bản build static export phục vụ dưới một đường dẫn con (giống GitHub Pages project site), trình duyệt Chromium trong Claude desktop app trên macOS (máy của chủ dự án), `crossOriginIsolated = false`. Các số là một lần đo, chỉ để định hướng.

## 1. Pyodide 314.0.8 (Python trong trình duyệt)

| Bước | Thời gian | Kết quả |
|---|---|---|
| Tải Pyodide lần đầu (CDN jsDelivr) | 1.4 s | OK |
| `loadPackage numpy` | 1.6 s | numpy 2.4.6 |
| `loadPackage scikit-learn` (kéo theo scipy, joblib) | **11.2 s** | scikit-learn 1.8.0 |
| LogisticRegression + kNN trên `make_moons` | 2.2 s (gồm import sklearn) | acc 0.89 / 0.94 |
| Chấm bài: code người học + assert | 1 ms | pass |
| JS gọi hàm Python `step()` 10 000 lần | **6 ms** (~0.6 µs/lần) | OK |
| Lỗi cú pháp | 2 ms | trả `SyntaxError` kèm traceback |
| `while True: pass`, timeout 3 s | 3 s | worker bị terminate, UI vẫn chạy |
| Khởi động lại sau timeout + numpy (từ cache trình duyệt) | 0.9 s | OK |

**Kết luận**
- ✅ Khả thi cho Code mode. Gọi hàm Python từ JS đủ nhanh để vẽ realtime (FR-C-06).
- ⚠️ **Pyodide ≥ 314 chỉ chạy trong module worker**, còn Turbopack đóng gói worker thành classic worker ("Classic web workers are not supported"). Cách xử lý: worker Python là file tĩnh [public/workers/pyodide.worker.mjs](../public/workers/pyodide.worker.mjs), không qua bundler.
- ⚠️ scikit-learn mất ~11 s lần đầu → chỉ tải khi lab cần; lab thuật toán cơ bản chỉ dùng numpy (~3 s tổng). Hiển thị thanh tiến độ "Đang chuẩn bị Python".
- ⚠️ Không có SharedArrayBuffer (Pages không đặt được COOP/COEP) → không ngắt được Python giữa chừng; timeout = terminate + tải lại (~1 s). Chấp nhận được.
- 🔧 Cần lọc traceback: bỏ các frame nội bộ `/lib/python314.zip/_pyodide/...`, chỉ hiện phần từ `File "<exec>"`.

## 2. TensorFlow.js 4.22 trong Web Worker

`navigator.gpu` có trong worker. Cả ba backend WebGPU, WebGL (OffscreenCanvas) và CPU đều khởi tạo được.

| Backend | MLP 2-8-8-1, 1000 mẫu, 20 epoch | CNN nhỏ (2 conv), 512 ảnh 28×28, 2 epoch (sau warm-up) |
|---|---|---|
| **core/ tự viết (TS)** | **50 ms** | — |
| TF.js CPU | 282 ms | 4 908 ms |
| TF.js WebGL | 16 277 ms ¹ | 356 ms |
| TF.js WebGPU | 2 100 ms ¹ | **172 ms** |

¹ Đo MLP không có warm-up nên gồm cả thời gian biên dịch shader; mạng tí hon nên chi phí mỗi lần dispatch GPU lớn hơn tính toán.

**Kết luận**
- ✅ **Mô hình nhỏ (lab 2D, ML cổ điển) dùng `core/` tự viết**: nhanh hơn TF.js 5–40 lần ở quy mô này, lại đọc được code. Xác nhận ADR-02.
- ✅ **CNN/ảnh/âm thanh dùng TF.js WebGPU**, fallback WebGL (chậm ~2×), CPU chỉ là phương án cuối (chậm ~30×, quá ngưỡng 60 s cho lab CV thật).
- Thứ tự chọn backend: `webgpu → webgl → cpu`; chạy 1 batch warm-up trước khi tính giờ / hiện tiến độ.
- Chưa thử WASM backend (`@tensorflow/tfjs-backend-wasm`): không có SharedArrayBuffer nên chỉ đơn luồng; để Phase 2 nếu cần cho Safari/Firefox.

## 3. Dung lượng bundle

| Phần | gzip |
|---|---|
| JS ban đầu trang `/vi/play/nn/` | 192 KB (< ngân sách 250 KB, NFR-01) |
| Chunk TF.js (+ WebGPU backend), chỉ nạp trong worker khi cần | 298 KB |
| Pyodide + numpy (CDN, ngoài bundle) | ~10 MB, cache trình duyệt |

## 4. Việc còn lại / chưa đo

- Firefox, Safari (WebGPU, module worker, Pyodide).
- Máy không có GPU rời / laptop yếu (máy tham chiếu trong SRS C2).
- Train mini GPT bằng TF.js WebGPU (spike riêng ở Phase 4).
- `coi-serviceworker` để bật SharedArrayBuffer trên Pages: chưa cần sau kết quả trên.
