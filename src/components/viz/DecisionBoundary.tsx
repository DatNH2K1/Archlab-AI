'use client';
import { useMemo } from 'react';
import type { Point } from '@/core/data';
import { classColor } from './colors';
import { Heatmap } from './Heatmap';

/** Model output heatmap over [-6, 6]² with data points (train: white ring, test: dark ring). */
export function DecisionBoundary({ grid, train, test, label, size = 300, showTest = true }: { grid: Float32Array | null; train: Point[]; test: Point[]; label: string; size?: number; showTest?: boolean }) {
  const mapped = useMemo(() => (grid ? Float32Array.from(grid, (v) => (v - 0.5) * 2) : null), [grid]);
  const px = (v: number) => ((v + 6) / 12) * size;
  return (
    <div className="relative overflow-hidden rounded-lg border border-line" style={{ width: size, height: size }}>
      <Heatmap values={mapped} size={size} intensity={0.55} className="absolute inset-0" />
      <svg width={size} height={size} className="absolute inset-0" role="img" aria-label={label}>
        {[-4, -2, 0, 2, 4].map((v) => (
          <g key={v} className="stroke-ink/10">
            <line x1={px(v)} x2={px(v)} y1={0} y2={size} />
            <line y1={px(v)} y2={px(v)} x1={0} x2={size} />
          </g>
        ))}
        {train.map((p, i) => <circle key={`a${i}`} cx={px(p.x1)} cy={size - px(p.x2)} r={3.4} fill={classColor(p.y)} stroke="var(--c-point-ring)" strokeWidth={1.2} />)}
        {showTest && test.map((p, i) => <circle key={`b${i}`} cx={px(p.x1)} cy={size - px(p.x2)} r={3.4} fill={classColor(p.y)} stroke="var(--c-point-ring-test)" strokeWidth={1.2} />)}
      </svg>
    </div>
  );
}
