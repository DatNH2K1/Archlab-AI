# 03 — SAD: Software Architecture Document

## 1. Tổng quan

Ứng dụng web **static, client-only**. Không backend. Kế thừa stack của ArchLab SAA để tái dùng kinh nghiệm và tooling.

```
┌──────────────────────────── Browser ─────────────────────────────┐
│  Next.js (App Router, static export) + next-intl                 │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────────┐  │
│  │ Pages/Routes │→ │ Lab Runtime  │→ │ Viz components          │  │
│  │ learn, play, │  │ (load lab    │  │ (D3/visx, Canvas2D,     │  │
│  │ data, review │  │  definition) │  │  WebGL/Three.js)        │  │
│  └──────────────┘  └──────┬───────┘  └────────────▲───────────┘  │
│                           │ postMessage (Comlink)  │ metrics      │
│                    ┌──────▼──────────────────────────────────┐   │
│                    │ ML Worker (Web Worker)                   │   │
│                    │  • core/ (thuật toán tự viết, TS)        │   │
│                    │  • TensorFlow.js (WebGPU/WebGL/WASM)     │   │
│                    │  • Transformers.js / ONNX Runtime Web    │   │
│                    │  • WebLLM (LLM nhỏ, WebGPU)              │   │
│                    └──────┬───────────────────────────────────┘   │
│                    ┌──────▼──────┐   ┌──────────────────────┐     │
│                    │ IndexedDB    │   │ localStorage          │    │
│                    │ datasets,    │   │ progress, settings    │    │
│                    │ models, runs │   └──────────────────────┘    │
│                    └─────────────┘                                │
└───────────────────────────────┬──────────────────────────────────┘
                                │ lazy fetch (chỉ khi mở lab)
                    ┌───────────▼───────────┐
                    │ Static host + CDN      │  datasets nhỏ (public/)
                    │ Hugging Face Hub       │  model weights lớn
                    └───────────────────────┘
```

## 2. Lựa chọn công nghệ

| Lớp | Lựa chọn | Lý do | Phương án khác |
|---|---|---|---|
| Framework | Next.js 16 + React 19, `output: 'export'` → GitHub Pages | Giống dự án trước, tooling sẵn (đã chốt Q1) | — |
| i18n | next-intl | Đã quen | — |
| Style | Tailwind v4 | Như trên | — |
| Tensor/NN | **TensorFlow.js** (backend WebGPU → WebGL → WASM) | Có autodiff, layers API, train được trong browser, hệ sinh thái mô hình (MobileNet, Speech Commands, MoveNet) | ONNX Runtime Web (chỉ inference + training hạn chế) |
| Thuật toán giảng dạy | **core/ tự viết bằng TS** (matrix, autograd mini, MLP, k-NN, tree, k-means…) | Mục tiêu học: code đọc được, step-by-step, visualize trạng thái trung gian | Dùng thư viện → mất tính giáo dục |
| Transformers/NLP/Audio | **Transformers.js** (ONNX) | Whisper, DistilBERT, embeddings, tokenizer HF | — |
| LLM chat | **WebLLM** (MLC) hoặc Transformers.js WebGPU | Chạy mô hình 0.5–1B lượng tử hoá | wllama (WASM, chậm hơn) |
| Vision realtime | TF.js models / MediaPipe Tasks | Pose, hand, face, detection | — |
| Biểu đồ 2D | **visx/D3** cho chart; Canvas2D cho heatmap mật độ cao | Kiểm soát cao, hiệu năng | Recharts (nhanh code nhưng kém linh hoạt), ECharts |
| 3D | react-three-fiber | Mặt loss 3D, embedding 3D | Plotly (nặng) |
| Board kéo-thả | **React Flow (@xyflow/react)** | Node/edge, zoom, validate | Tự viết như ArchLab SAA |
| Giảm chiều | umap-js, tsne-js trong worker | Chạy client | — |
| Công thức | KaTeX | Nhẹ | MathJax |
| Code editor | CodeMirror 6 | Nhẹ hơn Monaco nhiều | Monaco |
| Python runtime | Pyodide 314 trong **module worker tĩnh** (`public/workers/pyodide.worker.mjs`, không qua bundler), tải từ CDN khi cần | Python thật trong trình duyệt; xem [09-spike-results.md](09-spike-results.md) | JupyterLite (nặng hơn) |
| Worker RPC | Comlink | Gọi hàm worker như async | postMessage thủ công |
| Lưu trữ | idb-keyval / Dexie (IndexedDB) | Lưu tensor/binary lớn | — |
| State | Zustand | Nhẹ, dùng ngoài React được | Redux |
| Test | Vitest, Playwright, Storybook | Như dự án trước | — |

## 3. Cấu trúc thư mục đề xuất

```
src/
  app/[locale]/            # routes: /, /learn, /learn/[chapter]/[lab], /play/[kind], /data, /review
  core/                    # thuật toán tự viết, thuần TS, không phụ thuộc DOM
    tensor/  autograd/  nn/  optim/  ml/ (knn, tree, kmeans, svm, pca)  metrics/  data/ (generators)
  engine/
    worker.ts              # entry Web Worker
    backends.ts            # chọn TF.js backend, phát hiện WebGPU
    trainer.ts             # vòng lặp training chung, phát sự kiện metric
    models/                # adapter: tfjs, transformersjs, webllm
  labs/
    schema.ts              # zod schema LabDefinition
    registry.ts
    ch01-foundations/
      gradient-descent/
        lab.ts             # định nghĩa: playground, initialConfig, challenges, solution
        content.vi.md
        content.en.md
  components/
    viz/                   # DecisionBoundary, LossCurve, ConfusionMatrix, Spectrogram, AttentionMap, EmbeddingProjector…
    playground/            # NNPlayground, CVPlayground, AudioPlayground, LLMPlayground…
    builder/               # Pipeline Builder (React Flow)
    learn/                 # LabShell, ChallengePanel, HintPanel
  content/                 # bài học, câu hỏi, flashcard, glossary (vi/en)
  stores/                  # zustand: progress, runs, settings
  locales/{vi,en}/
public/datasets/           # dataset nhỏ (< 5 MB) đóng gói sẵn
tests/                     # e2e Playwright
```

## 4. Mô hình dữ liệu chính

```ts
type LabDefinition = {
  id: string;                    // "ch02.overfitting"
  chapter: string;
  modality: 'tabular' | 'timeseries' | 'image' | 'audio' | 'video' | 'text' | 'generative' | 'rl';
  playground: PlaygroundKind;    // 'nn2d' | 'ml-classic' | 'cnn' | 'audio' | 'pose' | 'mini-gpt' | ...
  initialConfig: PlaygroundConfig;
  locked?: (keyof PlaygroundConfig)[];   // tham số không cho chỉnh trong lab
  challenges: Challenge[];       // 1–3, ứng với số sao
  twists?: Twist[];
  solution: PlaygroundConfig;    // lời giải mẫu, test CI phải đạt
  naive?: PlaygroundConfig[];    // cấu hình ngây thơ, test CI phải KHÔNG đạt
  assets?: { url: string; sizeMB: number; license: string }[];
  seed: number;
};

type Challenge = {
  id: string;
  metric: 'test_accuracy' | 'test_loss' | 'f1' | 'r2' | 'mae' | 'perplexity' | 'params' | 'epochs' | 'train_time_ms';
  op: '>=' | '<=';
  value: number;
};

type RunRecord = {
  id: string; labId?: string; createdAt: number;
  config: PlaygroundConfig; seed: number; backend: string;
  history: { epoch: number; [metric: string]: number }[];
  final: Record<string, number>;
  weightsKey?: string;           // khoá IndexedDB
};

type Progress = Record<string /*labId*/, { stars: 0|1|2|3; bestRunId?: string; hintsUsed: number; quizPassed: boolean }>;
```

## 5. Luồng training

```
UI (LabShell)                  ML Worker
   │  start(config, seed) ───────►│ build dataset (core/data, deterministic seed)
   │                               │ build model (core/nn hoặc tfjs)
   │◄──── onEpoch({loss, acc, ─────│ loop epochs:
   │       snapshot}) (throttle    │   forward → loss → backward → optimizer.step
   │       ~30 Hz)                 │   mỗi K bước: tính grid decision boundary / feature maps
   │  pause/resume/stop ──────────►│
   │◄──── onDone(final metrics) ───│
   │  evaluate challenges (thuần, chạy main thread)
   │  save RunRecord + Progress
```

- Snapshot visualize (heatmap 50×50, trọng số) gửi bằng `Transferable` (Float32Array) để tránh copy.
- Throttle theo `requestAnimationFrame` phía UI.

## 6. Chiến lược tải mô hình/dữ liệu

| Loại | Kích thước | Cách |
|---|---|---|
| Dataset tổng hợp (2D, sin…) | 0 | Sinh bằng code |
| Iris, Titanic, housing, MNIST subset 10k | < 5 MB | `public/datasets`, nén |
| MobileNet v3 small, Speech Commands, MoveNet | 5–15 MB | CDN, cache IndexedDB |
| Whisper tiny, DistilBERT, MiniLM embeddings | 40–150 MB | HF Hub, hỏi xác nhận |
| LLM 0.5–1B (q4) | 300 MB–1 GB | Chỉ khi có WebGPU, xác nhận + thanh tiến độ |

## 7. Quyết định kiến trúc (ADR tóm tắt)

| # | Quyết định | Trạng thái |
|---|---|---|
| ADR-01 | Client-only, không backend | Đề xuất |
| ADR-02 | Hai tầng tính toán: `core/` tự viết cho lab nền tảng (minh bạch), TF.js/Transformers.js cho lab nặng | Đề xuất |
| ADR-03 | Mọi training trong Web Worker | Đề xuất |
| ADR-04 | Lab khai báo bằng dữ liệu (`LabDefinition`) + test lời giải mẫu trong CI | Đề xuất |
| ADR-05 | Next.js static export, deploy GitHub Pages | **Đã chốt** |
| ADR-07 | Code mode: Pyodide + JS sandbox trong worker riêng, không có server chấm bài | **Đã chốt** |
| ADR-06 | WebLLM vs Transformers.js cho chat LLM | **Cần quyết định** (spike ở Phase 4) |

## 8a. Chế độ Code

```
Editor (CodeMirror) ──run──► Code Worker (Pyodide | JS sandbox)
                               │ nạp starter + code người học + test
                               │ quá timeout 10 s → terminate worker
                               ├─► kết quả test ─► ChallengePanel
                               └─► hàm người học (vd. step(w, grad)) ─► Lab Runtime dùng để vẽ
```

- `LabDefinition` có thêm `code?: { language: 'python'|'ts'; starter; tests; hiddenTests; solution; bindings: string[] }`.
- `bindings` = tên hàm playground sẽ gọi từ code người học (FR-C-06): qua Comlink, với Python dùng `pyodide.globals.get(name)`.
- CI chạy `solution` qua cùng bộ test (Pyodide trong Node).

## 8. Rủi ro kỹ thuật & spike

Spike Pyodide và TF.js WebGPU đã làm, kết quả ở [09-spike-results.md](09-spike-results.md). Các mục 2–4 dưới đây vẫn mở.

0. Spike Pyodide + scikit-learn trong worker trên GitHub Pages (thời gian tải, cache).
1. Spike TF.js WebGPU trong Web Worker trên Safari/Firefox.
2. Spike train mini GPT 0.5–1M tham số bằng TF.js: tốc độ step/s trên M1.
3. Spike fine-tune LoRA trong trình duyệt (có thể chỉ khả thi với mô hình đồ chơi → lab LoRA dùng mini GPT tự train làm base).
4. Đo dung lượng bundle khi lazy-load TF.js + Transformers.js.

## 9. Build & deploy lên GitHub Pages

- `next.config.ts`: `output: 'export'`, `images.unoptimized: true`, `trailingSlash: true`, `basePath`/`assetPrefix` = `/<tên-repo>` (lấy từ `NEXT_PUBLIC_BASE_PATH`; rỗng khi chạy local hoặc dùng custom domain).
- Không dùng tính năng cần server: Route Handler động, middleware, ISR, `next/image` optimizer, Server Actions.
- **i18n**: middleware next-intl không chạy trên static export → dùng `app/[locale]/...` + `generateStaticParams` cho `vi`, `en`; trang gốc `/` render tiếng Việt hoặc chuyển tới `/vi/`. Khác ArchLab SAA (tiếng Việt ở `/`), cần chọn khi code.
- Route động (`/learn/[ch]/[lab]`) phải có `generateStaticParams` lấy từ lab registry.
- Thêm `public/.nojekyll` để GitHub Pages phục vụ thư mục `_next/`.
- `.github/workflows/deploy.yml`: `npm ci` → `npm test` → `npm run build` → `actions/upload-pages-artifact` (thư mục `out/`) → `actions/deploy-pages`.
- Giới hạn GitHub Pages: site ≤ 1 GB, file ≤ 100 MB, băng thông mềm 100 GB/tháng → **model weights không để trong repo**, tải từ Hugging Face Hub; dataset trong repo giữ < 50 MB.
- Không đặt được header HTTP → không có COOP/COEP → **không dùng được SharedArrayBuffer** (WASM đa luồng). Giải pháp: WASM đơn luồng, ưu tiên WebGPU; hoặc service worker `coi-serviceworker` giả lập COOP/COEP (cần spike).
