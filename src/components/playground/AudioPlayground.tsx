'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useRef, useState } from 'react';
import { midiToHz } from '@/core/audio';
import {
  noteChoices, noteNames, runSpectro, runWave, SPECTRO_RATE, type SpectroConfig, type SpectroMetrics, type WaveConfig, type WaveMetrics,
} from '@/engine/audio';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { useHelp } from '../ui/useHelp';

type Base<C, M> = { initialConfig: C; seed: number; locked?: (keyof C)[]; onFinish?: (m: M) => void; onConfigChange?: (cfg: C) => void };

function usePlayground<C extends object, M>({ initialConfig, onConfigChange, locked = [] }: Base<C, M>) {
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const set = <K extends keyof C>(k: K, v: C[K]) => setCfg((c) => ({ ...c, [k]: v }));
  return { cfg, set, isLocked: (k: keyof C) => locked.includes(k) };
}

const btn = 'rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-40';
const ghostBtn = 'rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:bg-canvas disabled:opacity-40';

/** Plays `seconds` of audio where `at(t)` gives the sample at time t (seconds), at a quiet volume. */
function play(at: (t: number) => number, seconds: number) {
  const Ctx = window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new Ctx();
  const buf = ctx.createBuffer(1, Math.round(ctx.sampleRate * seconds), ctx.sampleRate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < data.length; i++) data[i] = 0.2 * at(i / ctx.sampleRate) * Math.min(1, i / 400, (data.length - i) / 400);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  src.onended = () => void ctx.close();
  src.start();
}

// ---------------------------------------------------------------- 7.1

export function WavePlayground(props: Base<WaveConfig, WaveMetrics>) {
  const t = useTranslations('Audio');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runWave(cfg), [cfg]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);

  // Plot 3 ms: the true wave, the samples (stems) and the wave a listener reconstructs (the alias).
  const W = 560, H = 220, span = 0.003;
  const x = (s: number) => (s / span) * W;
  const y = (v: number) => H / 2 - v * (H / 2 - 12);
  const curve = (f: (s: number) => number) => Array.from({ length: 401 }, (_, i) => { const s = (i / 400) * span; return `${i ? 'L' : 'M'}${x(s).toFixed(1)},${y(f(s)).toFixed(1)}`; }).join('');
  const phase = 0.3;
  const nSamples = Math.floor(span * cfg.sampleRate) + 1;
  const sampleAt = (i: number) => run.quantized[i] ?? 0;
  // The alias has the same samples; for a folded tone the phase flips sign.
  const folded = (cfg.freq % cfg.sampleRate) > cfg.sampleRate / 2;
  const alias = (s: number) => (folded ? -Math.sin(2 * Math.PI * run.heard * s - phase) : Math.sin(2 * Math.PI * run.heard * s + phase));

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_240px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Slider label={t('freq')} value={cfg.freq} min={100} max={4000} step={50} format={(v) => `${v} Hz`} onChange={(v) => set('freq', v)} locked={isLocked('freq')} help={help('fields', 'freq')} />
          <Slider label={t('sampleRate')} value={cfg.sampleRate} min={400} max={8000} step={100} format={(v) => `${v} Hz`} onChange={(v) => set('sampleRate', v)} locked={isLocked('sampleRate')} help={help('fields', 'sampleRate')} />
          <Slider label={t('bits')} value={cfg.bits} min={2} max={16} step={1} format={(v) => t('bitsValue', { bits: v, levels: 2 ** v })} onChange={(v) => set('bits', v)} locked={isLocked('bits')} help={help('fields', 'bits')} />
          <p className="text-xs leading-relaxed text-muted">{t('waveHint', { nyquist: cfg.sampleRate / 2 })}</p>
          <div className="flex flex-wrap gap-2">
            <button type="button" className={ghostBtn} onClick={() => play((s) => Math.sin(2 * Math.PI * cfg.freq * s), 1)}>{t('playOriginal')}</button>
            <button type="button" className={ghostBtn} onClick={() => play((s) => run.quantized[Math.floor(s * cfg.sampleRate) % run.quantized.length] ?? 0, 1)}>{t('playSampled')}</button>
          </div>
        </div>
      </Card>
      <Card title={t('waveform')}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={t('waveform')}>
          <line x1={0} x2={W} y1={H / 2} y2={H / 2} className="stroke-line" />
          <path d={curve((s) => Math.sin(2 * Math.PI * cfg.freq * s + phase))} fill="none" className="stroke-muted" strokeWidth={1} />
          {run.metrics.alias_error > 0.01 && <path d={curve(alias)} fill="none" className="stroke-test" strokeWidth={2} strokeDasharray="5 3" />}
          {Array.from({ length: nSamples }, (_, i) => {
            const s = i / cfg.sampleRate;
            return <g key={i}><line x1={x(s)} x2={x(s)} y1={H / 2} y2={y(sampleAt(i))} className="stroke-accent" /><circle cx={x(s)} cy={y(sampleAt(i))} r={3.5} className="fill-accent" /></g>;
          })}
        </svg>
        <p className="mt-2 text-xs text-muted">{t('waveLegend')}</p>
      </Card>
      <Card title={t('results')}>
        <div className="grid grid-cols-1 gap-2">
          <MetricTile label={t('heard')} value={`${Math.round(run.heard)} Hz`} tone={run.metrics.alias_error <= 0.01 ? 'train' : 'test'} help={help('metrics', 'alias_error')} />
          <MetricTile label={t('nyquist')} value={`${cfg.sampleRate / 2} Hz`} />
          <MetricTile label={t('snr')} value={`${fmtMetric(run.metrics.snr_db)} dB`} help={help('metrics', 'snr_db')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 7.2

const MAX_HZ = 1000;

function Spectrogram({ frames, windowSize, onHover }: { frames: number[][]; windowSize: number; onHover: (p: { frame: number; bin: number } | null) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const bins = Math.ceil((MAX_HZ / SPECTRO_RATE) * windowSize);
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(frames.length, bins);
    let max = 1e-9;
    for (const f of frames) for (let b = 0; b < bins; b++) max = Math.max(max, f[b]!);
    frames.forEach((f, x) => {
      for (let b = 0; b < bins; b++) {
        // Decibel scale over 60 dB, low frequencies at the bottom.
        const db = 20 * Math.log10((f[b]! + 1e-9) / max);
        const v = Math.max(0, Math.min(1, 1 + db / 60));
        img.data.set([255 * Math.min(1, v * 1.6), 255 * Math.max(0, v * 1.4 - 0.4), 255 * Math.max(0, 0.5 - v) + 60 * v, 255], ((bins - 1 - b) * frames.length + x) * 4);
      }
    });
    ctx.putImageData(img, 0, 0);
  }, [frames, bins]);
  return (
    <canvas ref={ref} width={frames.length} height={bins} role="img" aria-label="spectrogram"
      className="h-72 w-full cursor-crosshair rounded border border-line [image-rendering:pixelated]"
      onMouseLeave={() => onHover(null)}
      onMouseMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        onHover({ frame: Math.floor(((e.clientX - r.left) / r.width) * frames.length), bin: Math.floor((1 - (e.clientY - r.top) / r.height) * bins) });
      }} />
  );
}

export function SpectroPlayground(props: Base<SpectroConfig, SpectroMetrics>) {
  const t = useTranslations('Audio');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runSpectro(cfg), [cfg]);
  const [hover, setHover] = useState<{ frame: number; bin: number } | null>(null);
  const [revealed, setRevealed] = useState(false);
  const res = SPECTRO_RATE / cfg.windowSize;
  const predict = (i: number, v: number) => { set('predictions', cfg.predictions.map((p, k) => (k === i ? v : p))); setRevealed(false); };
  const check = () => { setRevealed(true); props.onFinish?.(run.metrics); };
  const peak = hover ? run.frames[hover.frame]?.reduce((best, v, b, a) => (b * res <= MAX_HZ && v > a[best]! ? b : best), 1) : undefined;

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_300px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('windowSize')} value={cfg.windowSize} options={[64, 128, 256, 512, 1024, 2048] as const} format={(v) => t('windowValue', { n: v, ms: Math.round((v / SPECTRO_RATE) * 1000) })} onChange={(v) => set('windowSize', v)} locked={isLocked('windowSize')} help={help('fields', 'windowSize')} />
          <Select label={t('window')} value={cfg.window} options={['rect', 'hann'] as const} format={(v) => t(`windows.${v}`)} onChange={(v) => set('window', v)} locked={isLocked('window')} help={help('fields', 'window')} />
          <MetricTile label={t('resolution')} value={`${res.toFixed(1)} Hz`} help={help('metrics', 'freq_resolution')} />
          <p className="text-xs leading-relaxed text-muted">{t('spectroHint')}</p>
          <button type="button" className={ghostBtn} onClick={() => play((s) => run.signal[Math.floor(s * SPECTRO_RATE)] ?? 0, run.signal.length / SPECTRO_RATE)}>{t('playMelody')}</button>
        </div>
      </Card>
      <Card title={t('spectrogram')}>
        <Spectrogram frames={run.frames} windowSize={cfg.windowSize} onHover={setHover} />
        <p className="mt-2 font-mono text-xs text-muted">
          {hover ? t('hoverAt', { time: ((hover.frame * run.hop) / SPECTRO_RATE).toFixed(2), freq: Math.round(hover.bin * res), peak: Math.round((peak ?? 0) * res) }) : t('hoverHint')}
        </p>
        <div className="mt-3 grid grid-cols-6 gap-1 text-center font-mono text-[10px] text-muted">
          {noteChoices.map((m, i) => <span key={m} className="rounded bg-canvas px-1 py-0.5">{noteNames[i]} {midiToHz(m).toFixed(0)}</span>)}
        </div>
      </Card>
      <Card title={t('challenge')}>
        <div className="flex flex-col gap-4">
          <p className="text-sm text-muted">{t('notesPrompt')}</p>
          {cfg.predictions.map((p, i) => (
            <div key={i} className="flex flex-col gap-1.5">
              <Select label={t('note', { n: i + 1 })} value={p} options={[-1, ...noteChoices]} format={(m) => (m < 0 ? t('pick') : noteNames[m - 60]!)} onChange={(v) => predict(i, v)} />
              {revealed && <span className={`text-xs ${p === run.answers[i] ? 'text-train' : 'text-test'}`}>{p === run.answers[i] ? t('right') : t('wrong')}</span>}
            </div>
          ))}
          <button type="button" onClick={check} disabled={cfg.predictions.some((p) => p < 0)} className={btn}>{t('check')}</button>
        </div>
      </Card>
    </div>
  );
}
