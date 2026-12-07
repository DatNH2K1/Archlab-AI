'use client';
import { type Help, InfoTip } from './InfoTip';
import { useHelp } from './useHelp';

/** Small labelled number tile used in playground result panels. */
export function MetricTile({ label, value, tone, help }: { label: string; value?: string; tone?: 'train' | 'test'; help?: Help }) {
  const { infoLabel } = useHelp();
  const color = tone === 'train' ? 'text-train' : tone === 'test' ? 'text-test' : 'text-ink';
  return (
    <div className="rounded-lg bg-canvas px-2.5 py-2">
      <div className="flex min-h-[2lh] items-start justify-between gap-1 text-[10px] leading-tight font-medium tracking-wide text-muted uppercase">
        <span>{label}</span>
        {help && <InfoTip help={help} label={infoLabel(label)} />}
      </div>
      <div className={`font-mono text-base tabular-nums ${color}`}>{value ?? '–'}</div>
    </div>
  );
}

/** Formats a metric for display: ∞ for non-finite, otherwise up to 3 decimals. */
export const fmtMetric = (v: number | undefined) => (v === undefined ? '–' : Number.isFinite(v) ? String(Number(v.toFixed(3))) : '∞');
