import type { EpochMetrics } from '@/engine/train';

/** Train (green) and test (red) loss per epoch, with y-axis ticks. */
export function LossChart({ history, width = 300, height = 110, labels }: { history: EpochMetrics[]; width?: number; height?: number; labels: { train: string; test: string; chart: string; epoch: (n: number) => string } }) {
  const pad = { l: 30, r: 6, t: 6, b: 16 };
  const w = width - pad.l - pad.r;
  const h = height - pad.t - pad.b;
  const max = Math.max(0.1, ...history.flatMap((e) => [e.trainLoss, e.testLoss]));
  const n = Math.max(2, history.length);
  const x = (i: number) => pad.l + (i / (n - 1)) * w;
  const y = (v: number) => pad.t + h - (Math.min(v, max) / max) * h;
  const path = (k: 'trainLoss' | 'testLoss') => history.map((e, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(e[k]).toFixed(1)}`).join('');
  return (
    <figure className="flex flex-col gap-2">
      <svg width={width} height={height} role="img" aria-label={labels.chart} className="overflow-visible">
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={pad.l} x2={width - pad.r} y1={y(max * f)} y2={y(max * f)} className="stroke-line" />
            <text x={pad.l - 6} y={y(max * f) + 3} textAnchor="end" className="fill-subtle font-mono text-[9px]">{(max * f).toFixed(2)}</text>
          </g>
        ))}
        <text x={width - pad.r} y={height - 2} textAnchor="end" className="fill-subtle font-mono text-[9px]">{labels.epoch(history.length)}</text>
        {history.length > 0 && (
          <>
            <path d={path('trainLoss')} fill="none" stroke="var(--color-train)" strokeWidth={1.8} strokeLinejoin="round" />
            <path d={path('testLoss')} fill="none" stroke="var(--color-test)" strokeWidth={1.8} strokeLinejoin="round" />
          </>
        )}
      </svg>
      <figcaption className="flex gap-4 text-xs text-muted">
        <span className="flex items-center gap-1.5"><span className="h-0.5 w-3 rounded bg-train" />{labels.train}</span>
        <span className="flex items-center gap-1.5"><span className="h-0.5 w-3 rounded bg-test" />{labels.test}</span>
      </figcaption>
    </figure>
  );
}
