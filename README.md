# ArchLab AI — phòng thí nghiệm học AI/ML

Web app học AI/ML bằng mô phỏng tương tác chạy hoàn toàn trên trình duyệt: thuật toán, training, fine-tuning; dữ liệu bảng, dự đoán chuỗi thời gian, ảnh, âm thanh, video, LLM, generative. Kế thừa cách học "làm tay, có thử thách" của [ArchLab SAA-C03](https://github.com/DatNH2K1/Archlab-SAA-C03), lấy cảm hứng trực quan hoá từ [TensorFlow Playground](https://playground.tensorflow.org/) và [nn-playground](https://debilla.github.io/nn-playground/).

**Trạng thái**: tài liệu 0.3 (2026-12-07), đã chốt toàn bộ câu hỏi mở. Next.js static export → GitHub Pages; hai chế độ Interactive + Code (Python trước); license MIT (code) + CC BY 4.0 (nội dung).

## Chạy

Cần Node 20.19+.

```bash
npm install
npm run dev            # http://localhost:3000 → /vi/
npm test               # core (autograd, backprop) + cân bằng lab
npm run check:types
npm run build          # xuất trang tĩnh ra out/
npm run preview        # build tĩnh rồi phục vụ thư mục out/ tại http://localhost:4174/
```

Deploy: push lên `main`, workflow [.github/workflows/deploy.yml](.github/workflows/deploy.yml) build và đăng lên GitHub Pages (trong repo cần bật Settings → Pages → Source: GitHub Actions).

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `src/core/` | Thuật toán tự viết, thuần TS: RNG có seed, autograd vô hướng, MLP + backprop, optimizer (SGD/Momentum/Adam, L1/L2), dữ liệu 2D, đặc trưng |
| `src/engine/` | Cấu hình playground (zod), vòng lặp training, Web Worker (Comlink) |
| `src/labs/` | Định nghĩa lab (`LabDefinition`), chấm sao, test cân bằng: lời giải mẫu phải đạt đủ sao, cấu hình ngây thơ phải 0 sao |
| `src/components/` | Playground NN 2D, decision boundary, loss chart, màn lab |
| `src/app/[locale]/` | Route `vi`/`en`: trang chủ, `/learn/[labId]`, `/play/nn` |
| `src/locales/` | Chuỗi giao diện và nội dung lab |

## Bộ tài liệu

| # | Tài liệu | Nội dung |
|---|---|---|
| 01 | [Vision & Scope](docs/01-vision.md) | Bối cảnh, mục tiêu, persona, ngoài phạm vi, rủi ro |
| 02 | [SRS](docs/02-srs.md) | Yêu cầu chức năng (theo modality, có ưu tiên M/S/C), phi chức năng, use case |
| 03 | [Architecture (SAD)](docs/03-architecture.md) | Kiến trúc client-only, stack, cấu trúc thư mục, data model, ADR |
| 04 | [Curriculum](docs/04-curriculum.md) | 14 chapter, ~70 lab, thử thách mẫu |
| 05 | [UI/UX Spec](docs/05-ui-ux.md) | Sitemap, wireframe lab, component visualize, nguyên tắc |
| 06 | [Test Plan](docs/06-test-plan.md) | Chiến lược test, test case trọng yếu, DoD cho lab |
| 07 | [Roadmap](docs/07-roadmap.md) | 6 phase, milestone, backlog |
| 08 | [Decisions](docs/08-open-questions.md) | Các quyết định đã chốt |
| 09 | [Spike Results](docs/09-spike-results.md) | Đo Pyodide và TF.js (WebGPU/WebGL/CPU) trên trình duyệt |

Thứ tự đọc gợi ý: 01 → 08 → 04 → 02 → 03 → 05 → 06 → 07.
