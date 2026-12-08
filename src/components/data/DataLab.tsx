'use client';
import { useTranslations } from 'next-intl';
import { useMemo, useState } from 'react';
import { type DatasetName, generate2D } from '@/core/data';
import { generateStudents } from '@/core/foundations/students';
import { createRng } from '@/core/random';
import { type Cell, describe, fromRows, histogram, pairCorrelation, parseCsv, type Table } from '@/core/table';
import { Card } from '../ui/Card';
import { Select } from '../ui/Select';

const builtIn = ['students', 'circle', 'xor', 'gauss', 'spiral'] as const;
type Source = (typeof builtIn)[number] | 'upload';

const round = (v: number) => Math.round(v * 1000) / 1000;
function load(name: (typeof builtIn)[number]): Table {
  const rng = createRng(42);
  if (name === 'students') return fromRows(generateStudents(300, rng).map((s) => Object.fromEntries(Object.entries(s).map(([k, v]) => [k, round(v)]))));
  return fromRows(generate2D(name as DatasetName, 300, 0.1, rng).map((p) => ({ x1: round(p.x1), x2: round(p.x2), label: p.y > 0 ? 'positive' : 'negative' })));
}

/** Columns with few distinct values can colour the plots. */
const MAX_LABEL_VALUES = 10;
const PALETTE = ['var(--color-accent)', 'var(--color-test)', 'var(--color-train)', 'var(--color-star)', 'var(--color-pos)', 'var(--color-neg)', 'var(--color-muted)'];
const W = 420, H = 260, PAD = 30;

const fmt = (v: number) => (Number.isNaN(v) ? '—' : Math.abs(v) >= 1000 || Number.isInteger(v) ? String(Math.round(v)) : v.toFixed(2));
const heat = (v: number) => (Number.isNaN(v) ? 'transparent' : `color-mix(in oklab, var(${v >= 0 ? '--color-pos' : '--color-neg'}) ${Math.round(Math.abs(v) * 85)}%, transparent)`);

/** Data Lab (FR-D-01, FR-D-03): built-in or uploaded CSV, statistics, histogram, scatter and correlation heatmap. */
export function DataLab() {
  const t = useTranslations('Data');
  const [source, setSource] = useState<Source>('students');
  const [uploaded, setUploaded] = useState<{ name: string; table: Table } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const table = useMemo(() => (source === 'upload' && uploaded ? uploaded.table : load(source === 'upload' ? 'students' : source)), [source, uploaded]);

  const numeric = table.columns.filter((c) => c.numeric);
  const labelCandidates = table.columns.filter((c) => describe(c).distinct <= MAX_LABEL_VALUES);
  const [pick, setPick] = useState<{ hist?: string; x?: string; y?: string; label?: string }>({});
  // Fall back to sensible columns when the dataset changes and a picked column no longer exists.
  const col = (name: string | undefined, list = numeric, i = 0) => list.find((c) => c.name === name) ?? list[i];
  const histCol = col(pick.hist);
  const xCol = col(pick.x);
  const yCol = col(pick.y, numeric, 1);
  const labelCol = pick.label === '' ? undefined : (labelCandidates.find((c) => c.name === pick.label) ?? labelCandidates.find((c) => !c.numeric));
  const groups = labelCol?.values;

  const onFile = async (file: File) => {
    try {
      const parsed = parseCsv(await file.text());
      setUploaded({ name: file.name, table: parsed });
      setSource('upload');
      setPick({});
      setError(null);
    } catch (e) {
      setError(t('csvError', { message: e instanceof Error ? e.message : String(e) }));
    }
  };

  const rows = table.columns[0]?.values.length ?? 0;
  const hist = histCol ? histogram(histCol.values, 20, groups) : null;
  const keys = hist?.keys ?? [];
  const color = (g: Cell | undefined) => (groups ? PALETTE[keys.indexOf(String(g)) % PALETTE.length] : PALETTE[0]);

  return (
    <main className="mx-auto flex max-w-7xl flex-col gap-4 px-6 py-8">
      <div className="flex flex-col gap-1">
        <h1 className="text-3xl font-semibold tracking-tight">{t('title')}</h1>
        <p className="text-muted">{t('intro')}</p>
      </div>

      <Card>
        <div className="flex flex-wrap items-end gap-3 text-sm">
          <div className="w-56">
            <Select<Source> label={t('dataset')} value={source} options={uploaded ? [...builtIn, 'upload'] : builtIn}
              format={(d) => (d === 'upload' ? uploaded!.name : t(`datasets.${d}`))} onChange={(d) => { setSource(d); setPick({}); }} />
          </div>
          <label className="mt-auto flex h-9 cursor-pointer items-center rounded-lg border border-line px-3 py-1.5 hover:border-accent/50">
            {t('upload')}
            <input type="file" accept=".csv,text/csv" className="hidden" onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
          </label>
          <div className="w-44">
            <Select label={t('colorBy')} value={labelCol?.name ?? ''} options={['', ...labelCandidates.map((c) => c.name)]}
              format={(v) => v || t('none')} onChange={(v) => setPick((p) => ({ ...p, label: v }))} />
          </div>
          <span className="mt-auto ml-auto py-2 text-muted">{t('shape', { rows, cols: table.columns.length })}</span>
        </div>
        {error && <p className="mt-3 rounded-lg bg-test/10 px-3 py-2 text-sm text-test">{error}</p>}
        <p className="mt-3 text-xs text-muted">{t('privacy')}</p>
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title={t('preview')}>
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead><tr>{table.columns.map((c) => <th key={c.name} className="border-b border-line px-2 py-1 text-left font-medium text-muted">{c.name}</th>)}</tr></thead>
              <tbody>
                {Array.from({ length: Math.min(8, rows) }, (_, i) => (
                  <tr key={i}>{table.columns.map((c) => <td key={c.name} className="border-b border-line/60 px-2 py-1 font-mono">{c.values[i] === null ? <span className="text-test">∅</span> : String(c.values[i])}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title={t('stats')}>
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead>
                <tr>{['column', 'count', 'missing', 'mean', 'std', 'min', 'max', 'distinct'].map((h) => <th key={h} className="border-b border-line px-2 py-1 text-left font-medium text-muted">{t(`stat.${h}`)}</th>)}</tr>
              </thead>
              <tbody>
                {table.columns.map((c) => {
                  const s = describe(c);
                  return (
                    <tr key={c.name}>
                      <td className="border-b border-line/60 px-2 py-1 font-medium">{c.name}{!c.numeric && <span className="ml-1 text-muted">({t('text')})</span>}</td>
                      {[s.count, s.missing, s.mean, s.std, s.min, s.max, s.distinct].map((v, i) => (
                        <td key={i} className={`border-b border-line/60 px-2 py-1 font-mono ${i === 1 && v > 0 ? 'text-test' : ''}`}>{fmt(v)}</td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title={t('histogram')} aside={numeric.length > 0 && (
          <div className="w-36"><Select hideLabel label={t('histogram')} value={histCol!.name} options={numeric.map((c) => c.name)} onChange={(v) => setPick((p) => ({ ...p, hist: v }))} /></div>
        )}>
          {hist && hist.counts.length > 0 ? (
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={t('histogram')}>
              {(() => {
                const max = Math.max(...hist.counts.map((b) => b.reduce((s, v) => s + v, 0)));
                const bw = (W - PAD - 8) / hist.counts.length;
                return hist.counts.map((b, i) => {
                  let y = H - PAD;
                  return b.map((n, k) => {
                    const h = (n / max) * (H - PAD - 10);
                    y -= h;
                    return <rect key={`${i}-${k}`} x={PAD + i * bw + 1} y={y} width={bw - 2} height={h} fill={PALETTE[k % PALETTE.length]} opacity={0.75} />;
                  });
                });
              })()}
              <line x1={PAD} x2={W - 8} y1={H - PAD} y2={H - PAD} className="stroke-line" />
              <text x={PAD} y={H - 10} className="fill-muted text-[10px]">{fmt(hist.edges[0]!)}</text>
              <text x={W - 8} y={H - 10} textAnchor="end" className="fill-muted text-[10px]">{fmt(hist.edges.at(-1)!)}</text>
            </svg>
          ) : <p className="text-sm text-muted">{t('noNumeric')}</p>}
          {groups && <Legend keys={keys} />}
        </Card>

        <Card title={t('scatter')} aside={numeric.length > 1 && (
          <span className="flex gap-1.5">
            <div className="w-32"><Select hideLabel label="x" value={xCol!.name} options={numeric.map((c) => c.name)} onChange={(v) => setPick((p) => ({ ...p, x: v }))} /></div>
            <div className="w-32"><Select hideLabel label="y" value={yCol!.name} options={numeric.map((c) => c.name)} onChange={(v) => setPick((p) => ({ ...p, y: v }))} /></div>
          </span>
        )}>
          {xCol && yCol ? (
            <>
              <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={t('scatter')}>
                {(() => {
                  const xs = xCol.values, ys = yCol.values;
                  const nx = xs.filter((v): v is number => typeof v === 'number'), ny = ys.filter((v): v is number => typeof v === 'number');
                  const [x0, x1, y0, y1] = [Math.min(...nx), Math.max(...nx), Math.min(...ny), Math.max(...ny)];
                  return xs.map((x, i) => {
                    const y = ys[i];
                    if (typeof x !== 'number' || typeof y !== 'number') return null;
                    return <circle key={i} r={2.5} opacity={0.7} fill={color(groups?.[i])}
                      cx={PAD + ((x - x0) / (x1 - x0 || 1)) * (W - PAD - 12) + 2} cy={H - PAD - ((y - y0) / (y1 - y0 || 1)) * (H - PAD - 14) - 2} />;
                  });
                })()}
                <rect x={PAD} y={6} width={W - PAD - 8} height={H - PAD - 6} className="fill-none stroke-line" />
                <text x={(W + PAD) / 2} y={H - 10} textAnchor="middle" className="fill-muted text-[11px]">{xCol.name}</text>
                <text x={12} y={(H - PAD) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(H - PAD) / 2})`} className="fill-muted text-[11px]">{yCol.name}</text>
              </svg>
              <p className="mt-1 text-center font-mono text-sm">r = {fmt(pairCorrelation(xCol.values, yCol.values))}</p>
            </>
          ) : <p className="text-sm text-muted">{t('noNumeric')}</p>}
          {groups && <Legend keys={keys} />}
        </Card>
      </div>

      {numeric.length > 1 && (
        <Card title={t('correlation')}>
          <div className="overflow-x-auto">
            <table className="mx-auto border-separate border-spacing-0.5 text-[11px]">
              <thead><tr><th />{numeric.map((c) => <th key={c.name} className="px-1 font-normal text-muted">{c.name}</th>)}</tr></thead>
              <tbody>
                {numeric.map((a) => (
                  <tr key={a.name}>
                    <th className="pr-2 text-right font-normal text-muted">{a.name}</th>
                    {numeric.map((b) => {
                      const r = pairCorrelation(a.values, b.values);
                      return (
                        <td key={b.name} className="size-11 cursor-pointer rounded text-center font-mono" style={{ background: heat(r) }} title={`${a.name} × ${b.name}`}
                          onClick={() => setPick((p) => ({ ...p, x: a.name, y: b.name }))}>{fmt(r)}</td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-2 text-center text-xs text-muted">{t('correlationHint')}</p>
          </div>
        </Card>
      )}
    </main>
  );
}

function Legend({ keys }: { keys: string[] }) {
  return (
    <div className="mt-2 flex flex-wrap justify-center gap-3 text-xs">
      {keys.map((k, i) => (
        <span key={k} className="flex items-center gap-1.5"><span className="size-2.5 rounded-full" style={{ background: PALETTE[i % PALETTE.length] }} />{k}</span>
      ))}
    </div>
  );
}
