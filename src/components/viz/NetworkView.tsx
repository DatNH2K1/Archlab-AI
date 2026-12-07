'use client';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { ActivationName } from '@/core/activations';
import { allFeatures, type FeatureName, featureFns } from '@/core/features';
import type { NetworkSnapshot } from '@/engine/train';
import { IconButton } from '../ui/Controls';
import { Heatmap } from './Heatmap';

const NODE = 34;
const ROW = 46;
/** Column spacing: as wide as this, shrunk to fit the container down to MIN_COL, then it scrolls. */
const MAX_COL = 116;
const MIN_COL = 70;
const TOP = 44;

type Props = {
  features: FeatureName[];
  hiddenLayers: number[];
  activation: ActivationName;
  snapshot: NetworkSnapshot | null;
  disabled: boolean;
  featuresLocked: boolean;
  lockedNotice: string;
  featureLabel: (f: FeatureName) => string;
  neuronsLabel: (n: number) => string;
  addNeuronLabel: string;
  removeNeuronLabel: string;
  onToggleFeature: (f: FeatureName) => void;
  onNeurons: (layer: number, delta: number) => void;
};

function featureThumbs(size = 20) {
  return Object.fromEntries(
    allFeatures.map((f) => {
      const v = new Float32Array(size * size);
      for (let r = 0; r < size; r++) for (let c = 0; c < size; c++) v[r * size + c] = featureFns[f](-6 + (12 * (c + 0.5)) / size, 6 - (12 * (r + 0.5)) / size);
      const max = Math.max(1e-9, ...v.map(Math.abs));
      return [f, v.map((x) => x / max)];
    }),
  ) as Record<FeatureName, Float32Array>;
}

/** TensorFlow-Playground-style network diagram: neuron heatmaps, edges weighted by sign and magnitude. */
export function NetworkView({ features, hiddenLayers, activation, snapshot, disabled, featuresLocked, lockedNotice, featureLabel, neuronsLabel, addNeuronLabel, removeNeuronLabel, onToggleFeature, onNeurons }: Props) {
  const thumbs = useMemo(() => featureThumbs(), []);
  const box = useRef<HTMLDivElement>(null);
  const [boxWidth, setBoxWidth] = useState(0);
  useEffect(() => {
    if (!box.current) return;
    const ro = new ResizeObserver(([e]) => setBoxWidth(e!.contentRect.width));
    ro.observe(box.current);
    return () => ro.disconnect();
  }, []);
  const columns = [allFeatures.length, ...hiddenLayers, 1];
  const maxRows = Math.max(...columns);
  const height = TOP + maxRows * ROW;
  const COL = boxWidth ? Math.max(MIN_COL, Math.min(MAX_COL, (boxWidth - NODE - 60) / (columns.length - 1))) : MAX_COL;
  const width = (columns.length - 1) * COL + NODE + 60;
  const yOf = (count: number, i: number) => TOP + ((maxRows - count) * ROW) / 2 + i * ROW;
  const xOf = (c: number) => 30 + c * COL;

  const mapHidden = (v: number) => (activation === 'sigmoid' ? (v - 0.5) * 2 : activation === 'tanh' ? v : Math.tanh(v));

  // Edge list: layer 0 comes from active features only, positioned at their row among all features.
  const edges: { x1: number; y1: number; x2: number; y2: number; w: number }[] = [];
  if (snapshot) {
    snapshot.weights.forEach((W, l) => {
      const nOut = columns[l + 1]!;
      const srcRows = l === 0 ? features.map((f) => allFeatures.indexOf(f)) : Array.from({ length: columns[l]! }, (_, i) => i);
      const nIn = srcRows.length;
      for (let j = 0; j < nOut; j++) {
        for (let i = 0; i < nIn; i++) {
          edges.push({ x1: xOf(l) + NODE, y1: yOf(columns[l]!, srcRows[i]!) + NODE / 2, x2: xOf(l + 1), y2: yOf(nOut, j) + NODE / 2, w: W[j * nIn + i] ?? 0 });
        }
      }
    });
  }

  return (
    <div className="flex flex-col gap-2">
      {featuresLocked && (
        <p className="flex w-fit items-center gap-1.5 rounded-md bg-canvas px-2 py-1 text-[11px] text-muted">
          <svg aria-hidden viewBox="0 0 16 16" className="size-3 fill-subtle"><path d="M5 7V5a3 3 0 1 1 6 0v2h.5A1.5 1.5 0 0 1 13 8.5v5a1.5 1.5 0 0 1-1.5 1.5h-7A1.5 1.5 0 0 1 3 13.5v-5A1.5 1.5 0 0 1 4.5 7H5Zm1.5 0h3V5a1.5 1.5 0 0 0-3 0v2Z" /></svg>
          {lockedNotice}
        </p>
      )}
    <div ref={box} className="overflow-x-auto">
      <div className="relative" style={{ width, height }}>
        <svg width={width} height={height} className="absolute inset-0">
          {edges.map((e, k) => {
            const mx = (e.x1 + e.x2) / 2;
            return (
              <path key={k} d={`M${e.x1},${e.y1} C${mx},${e.y1} ${mx},${e.y2} ${e.x2},${e.y2}`} fill="none"
                stroke={e.w >= 0 ? 'var(--color-pos)' : 'var(--color-neg)'} strokeOpacity={Math.min(0.9, 0.15 + Math.abs(e.w) * 0.35)} strokeWidth={Math.min(5, 0.4 + Math.abs(e.w) * 1.4)}>
                <title>{e.w.toFixed(3)}</title>
              </path>
            );
          })}
        </svg>

        {allFeatures.map((f, i) => {
          const on = features.includes(f);
          return (
            <button key={f} type="button" disabled={disabled || featuresLocked} onClick={() => onToggleFeature(f)} title={featureLabel(f)}
              className={`absolute flex items-center gap-2 transition ${on ? '' : featuresLocked ? 'opacity-25' : 'opacity-35 hover:opacity-70'} ${featuresLocked ? 'cursor-not-allowed' : ''} disabled:cursor-not-allowed`}
              style={{ left: xOf(0) - 26 - 4, top: yOf(columns[0]!, i) }}>
              <span className="w-6 text-right font-mono text-[10px] text-muted">{featureLabel(f)}</span>
              <Heatmap values={thumbs[f]} size={NODE} className={`rounded-md border-2 ${on ? 'border-accent' : 'border-line'}`} />
            </button>
          );
        })}

        {hiddenLayers.map((n, l) => (
          <div key={`h${l}`}>
            <div className="absolute flex flex-col items-center gap-1" style={{ left: xOf(l + 1) - 23, top: 0, width: NODE + 46 }}>
              <div className="flex gap-1">
                <IconButton size="sm" label={addNeuronLabel} disabled={disabled || n >= 8} onClick={() => onNeurons(l, 1)}><span className="text-sm leading-none">+</span></IconButton>
                <IconButton size="sm" label={removeNeuronLabel} disabled={disabled || n <= 1} onClick={() => onNeurons(l, -1)}><span className="text-sm leading-none">−</span></IconButton>
              </div>
              <span className="text-[10px] whitespace-nowrap text-muted">{neuronsLabel(n)}</span>
            </div>
            {Array.from({ length: n }, (_, j) => (
              <div key={j} className="absolute" style={{ left: xOf(l + 1), top: yOf(n, j) }}>
                <Heatmap values={snapshot?.neurons[l]?.[j]?.map(mapHidden) ?? null} size={NODE} className="rounded-md border border-line bg-surface shadow-sm" />
              </div>
            ))}
          </div>
        ))}

        <div className="absolute" style={{ left: xOf(columns.length - 1), top: yOf(1, 0) }}>
          <Heatmap values={snapshot?.neurons.at(-1)?.[0]?.map((v) => (v - 0.5) * 2) ?? null} size={NODE} className="rounded-md border-2 border-ink/70" />
        </div>
      </div>
    </div>
    </div>
  );
}
