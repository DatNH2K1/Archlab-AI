'use client';
import type { NormalizedLandmark } from '@mediapipe/tasks-vision';
import { useTranslations } from 'next-intl';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { jointAngle, kneeAngle, type SquatFrame, torsoLean } from '@/core/pose';
import {
  type GestureConfig, type GestureMetrics, gestureAccuracy, HAND_EDGES, handFeatures, jointIndices, knnPredict, loadHand, loadPose, POSE_EDGES,
  type PoseConfig, type PoseMetrics,
} from '@/engine/mediapipe';
import { runSquat, type SquatConfig, type SquatFeature, squatFeatureNames, squatFeatures, type SquatMetrics } from '@/engine/pose';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { Switch } from '../ui/Switch';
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

type CamState = 'off' | 'starting' | 'on' | 'denied';
type ModelState = 'idle' | 'loading' | 'ready' | 'error';

/** Webcam plus a MediaPipe landmarker run on every animation frame; `onFrame` gets the landmarks of the first person/hand. */
function useLandmarkCamera(load: typeof loadPose | typeof loadHand, onFrame: (lm: NormalizedLandmark[] | null) => void) {
  const video = useRef<HTMLVideoElement>(null);
  const [camera, setCamera] = useState<CamState>('off');
  const [model, setModel] = useState<ModelState>('idle');
  const raf = useRef(0);
  const cb = useRef(onFrame);
  useEffect(() => { cb.current = onFrame; }, [onFrame]);
  useEffect(() => () => { cancelAnimationFrame(raf.current); (video.current?.srcObject as MediaStream | null)?.getTracks().forEach((tr) => tr.stop()); }, []);

  const start = async () => {
    setCamera('starting');
    setModel('loading');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' }, audio: false });
      video.current!.srcObject = stream;
      await video.current!.play();
      setCamera('on');
    } catch { setCamera('denied'); setModel('idle'); return; }
    let landmarker: Awaited<ReturnType<typeof load>>;
    try { landmarker = await load(); setModel('ready'); } catch { setModel('error'); return; }
    let last = -1;
    const loop = () => {
      const v = video.current;
      if (v && v.readyState >= 2 && v.currentTime !== last) {
        last = v.currentTime;
        const res = landmarker.detectForVideo(v, performance.now());
        cb.current(res.landmarks[0] ?? null);
      }
      raf.current = requestAnimationFrame(loop);
    };
    loop();
  };
  return { video, camera, model, start };
}

/** Mirrored video with landmarks and edges drawn on top. */
function Overlay({ video, lm, edges, highlight = [] }: { video: React.RefObject<HTMLVideoElement | null>; lm: NormalizedLandmark[] | null; edges: [number, number][]; highlight?: number[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current, ctx = c?.getContext('2d');
    if (!c || !ctx) return;
    ctx.clearRect(0, 0, c.width, c.height);
    if (!lm) return;
    const P = (i: number) => [(1 - lm[i]!.x) * c.width, lm[i]!.y * c.height] as const;
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(80,140,255,0.9)';
    for (const [a, b] of edges) { if (!lm[a] || !lm[b]) continue; ctx.beginPath(); ctx.moveTo(...P(a)); ctx.lineTo(...P(b)); ctx.stroke(); }
    lm.forEach((_, i) => { ctx.fillStyle = highlight.includes(i) ? '#f97316' : '#ffffff'; ctx.beginPath(); ctx.arc(...P(i), highlight.includes(i) ? 7 : 3, 0, 7); ctx.fill(); });
  }, [lm, edges, highlight]);
  return (
    <div className="relative overflow-hidden rounded-lg border border-line bg-canvas">
      <video ref={video} playsInline muted className="aspect-[4/3] w-full -scale-x-100 object-cover" />
      <canvas ref={ref} width={640} height={480} className="pointer-events-none absolute inset-0 h-full w-full" />
    </div>
  );
}

function CameraStatus({ camera, model, onStart }: { camera: CamState; model: ModelState; onStart: () => void }) {
  const t = useTranslations('Pose');
  if (camera === 'off') return <button type="button" className={btn} onClick={onStart}>{t('startCamera')}</button>;
  const msg = camera === 'denied' ? t('denied') : model === 'loading' ? t('loadingModel') : model === 'error' ? t('modelError') : camera === 'starting' ? t('starting') : null;
  return msg ? <p className="text-xs text-muted">{msg}</p> : null;
}

// ---------------------------------------------------------------- 8.2

export function PoseCamPlayground(props: Base<PoseConfig, PoseMetrics>) {
  const t = useTranslations('Pose');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [lm, setLm] = useState<NormalizedLandmark[] | null>(null);
  const [angle, setAngle] = useState<number | null>(null);
  const smooth = useRef<number | null>(null);
  const cfgRef = useRef(cfg);
  useEffect(() => { cfgRef.current = cfg; smooth.current = null; }, [cfg]);
  const recording = useRef<number[] | null>(null);
  const [result, setResult] = useState<PoseMetrics | null>(null);
  const [countdown, setCountdown] = useState(0);

  const onFrame = useCallback((l: NormalizedLandmark[] | null) => {
    setLm(l);
    const c = cfgRef.current;
    const [a, b, d] = jointIndices(c);
    if (!l || [a, b, d].some((i) => (l[i]!.visibility ?? 1) < c.minVisibility)) { setAngle(null); return; }
    const raw = jointAngle(l[a]!, l[b]!, l[d]!);
    smooth.current = smooth.current === null ? raw : c.smoothing * smooth.current + (1 - c.smoothing) * raw;
    setAngle(smooth.current);
    recording.current?.push(smooth.current);
  }, []);
  const cam = useLandmarkCamera(loadPose, onFrame);

  // A 3-second countdown to get into position, then 2 seconds of measurement.
  const measure = () => {
    setResult(null);
    setCountdown(3);
    const tick = (n: number) => {
      if (n > 0) { setCountdown(n); setTimeout(() => tick(n - 1), 1000); return; }
      setCountdown(0);
      recording.current = [];
      setTimeout(() => {
        const r = recording.current ?? [];
        recording.current = null;
        if (!r.length) { setResult({ angle_error: 180, angle_jitter: 0 }); return; }
        const mean = r.reduce((s, v) => s + v, 0) / r.length;
        const m: PoseMetrics = { angle_error: Math.abs(mean - cfgRef.current.target), angle_jitter: Math.sqrt(r.reduce((s, v) => s + (v - mean) ** 2, 0) / r.length) };
        setResult(m);
        props.onFinish?.(m);
      }, 2000);
    };
    tick(3);
  };

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('joint')} value={cfg.joint} options={['elbow', 'knee'] as const} format={(v) => t(`joints.${v}`)} onChange={(v) => set('joint', v)} locked={isLocked('joint')} />
          <Select label={t('side')} value={cfg.side} options={['left', 'right'] as const} format={(v) => t(`sides.${v}`)} onChange={(v) => set('side', v)} locked={isLocked('side')} />
          <Slider label={t('smoothing')} value={cfg.smoothing} min={0} max={0.95} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('smoothing', v)} locked={isLocked('smoothing')} help={help('fields', 'smoothing')} />
          <Slider label={t('minVisibility')} value={cfg.minVisibility} min={0} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('minVisibility', v)} locked={isLocked('minVisibility')} help={help('fields', 'minVisibility')} />
          <p className="text-xs leading-relaxed text-muted">{t('poseHint')}</p>
        </div>
      </Card>
      <Card title={t('camera')}>
        <div className="flex flex-col gap-3">
          <Overlay video={cam.video} lm={lm} edges={POSE_EDGES} highlight={jointIndices(cfg)} />
          <CameraStatus camera={cam.camera} model={cam.model} onStart={cam.start} />
          <p className="text-xs text-muted">{t('privacy')}</p>
        </div>
      </Card>
      <Card title={t('challenge')}>
        <div className="flex flex-col gap-3">
          <p className="text-sm text-muted">{t('posePrompt', { target: cfg.target, joint: t(`joints.${cfg.joint}`) })}</p>
          <MetricTile label={t('angleNow')} value={angle === null ? undefined : `${Math.round(angle)}°`} tone={angle !== null && Math.abs(angle - cfg.target) <= 5 ? 'train' : undefined} />
          <button type="button" className={btn} disabled={cam.model !== 'ready' || countdown > 0} onClick={measure}>{countdown > 0 ? t('countdown', { n: countdown }) : t('measure')}</button>
          {result && <div className="grid grid-cols-2 gap-2">
            <MetricTile label={t('angleError')} value={`${fmtMetric(result.angle_error)}°`} help={help('metrics', 'angle_error')} />
            <MetricTile label={t('jitter')} value={`${fmtMetric(result.angle_jitter)}°`} help={help('metrics', 'angle_jitter')} />
          </div>}
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 8.3

function StickFigure({ frame, label }: { frame: SquatFrame; label: string }) {
  const s = 170, P = (p: { x: number; y: number }) => [100 + p.x * s, 40 + (p.y - 0.2) * s] as const;
  const pts = [frame.ankle, frame.knee, frame.hip, frame.shoulder];
  return (
    <svg viewBox="0 0 240 200" className="w-full" role="img" aria-label={label}>
      <line x1={0} x2={240} y1={P(frame.ankle)[1]} y2={P(frame.ankle)[1]} className="stroke-line" />
      <polyline points={pts.map((p) => P(p).join(',')).join(' ')} fill="none" className="stroke-accent" strokeWidth={4} strokeLinecap="round" strokeLinejoin="round" />
      <circle cx={P(frame.shoulder)[0] + 6} cy={P(frame.shoulder)[1] - 16} r={12} className="fill-none stroke-accent" strokeWidth={3} />
      {pts.map((p, i) => <circle key={i} cx={P(p)[0]} cy={P(p)[1]} r={4} className="fill-ink" />)}
    </svg>
  );
}

export function SquatPlayground(props: Base<SquatConfig, SquatMetrics>) {
  const t = useTranslations('Pose');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runSquat(cfg, props.seed), [cfg, props.seed]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);
  const [rep, setRep] = useState(0);
  const [f, setF] = useState(0);
  const r = run.test[rep]!;
  useEffect(() => {
    const id = setInterval(() => setF((v) => (v + 1) % r.frames.length), 60);
    return () => clearInterval(id);
  }, [r]);
  const frame = r.frames[f % r.frames.length]!;
  const toggle = (name: SquatFeature, on: boolean) => set('features', on ? [...cfg.features, name] : cfg.features.filter((x) => x !== name));
  const [fx, fy] = [run.feats[0], run.feats[1]];

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-3">
          <p className="text-xs font-medium text-muted">{t('featuresTitle')}</p>
          {squatFeatureNames.map((name) => <Switch key={name} checked={cfg.features.includes(name)} onChange={(v) => !isLocked('features') && toggle(name, v)} label={t(`squatFeatures.${name}`)} />)}
          <Slider label={t('trainReps')} value={cfg.trainReps} min={10} max={200} step={10} onChange={(v) => set('trainReps', v)} locked={isLocked('trainReps')} />
          <Slider label={t('epochs')} value={cfg.epochs} min={1} max={500} step={1} onChange={(v) => set('epochs', v)} locked={isLocked('epochs')} />
        </div>
      </Card>
      <Card title={t('reps')}>
        <div className="grid gap-4 md:grid-cols-2">
          <div className="flex flex-col gap-2">
            <StickFigure frame={frame} label={t('repLabel')} />
            <div className="flex flex-wrap gap-2 text-xs">
              <span className={`rounded px-1.5 py-0.5 ${r.good ? 'bg-train/15 text-train' : 'bg-test/15 text-test'}`}>{t('truth', { label: t(r.good ? 'good' : 'bad') })}</span>
              <span className={`rounded px-1.5 py-0.5 ${run.pred[rep] === (r.good ? 1 : 0) ? 'bg-train/15 text-train' : 'bg-test/15 text-test'}`}>{t('predicted', { label: t(run.pred[rep] ? 'good' : 'bad') })}</span>
            </div>
            <p className="font-mono text-xs text-muted">{t('liveAngles', { knee: Math.round(kneeAngle(frame)), lean: Math.round(torsoLean(frame)) })}</p>
            <div className="flex gap-2">
              <button type="button" className={ghostBtn} onClick={() => { setRep((v) => (v + run.test.length - 1) % run.test.length); setF(0); }}>{t('prevRep')}</button>
              <button type="button" className={ghostBtn} onClick={() => { setRep((v) => (v + 1) % run.test.length); setF(0); }}>{t('nextRep')}</button>
            </div>
          </div>
          {fx && fy ? (
            <svg viewBox="0 0 220 200" className="w-full" role="img" aria-label={t('scatter')}>
              {(() => {
                const xs = run.test.map((x) => squatFeatures[fx](x)), ys = run.test.map((x) => squatFeatures[fy](x));
                const sx = (v: number) => 20 + ((v - Math.min(...xs)) / ((Math.max(...xs) - Math.min(...xs)) || 1)) * 190;
                const sy = (v: number) => 180 - ((v - Math.min(...ys)) / ((Math.max(...ys) - Math.min(...ys)) || 1)) * 170;
                return <>
                  {run.test.map((x, i) => <circle key={i} cx={sx(xs[i]!)} cy={sy(ys[i]!)} r={i === rep ? 5 : 2.5} className={x.good ? 'fill-train' : 'fill-test'} opacity={run.pred[i] === (x.good ? 1 : 0) ? 0.8 : 0.3} />)}
                  <text x={110} y={198} textAnchor="middle" className="fill-muted text-[9px]">{t(`squatFeatures.${fx}`)}</text>
                  <text x={8} y={100} transform="rotate(-90 8 100)" textAnchor="middle" className="fill-muted text-[9px]">{t(`squatFeatures.${fy}`)}</text>
                </>;
              })()}
            </svg>
          ) : <p className="self-center text-xs text-muted">{t('scatterHint')}</p>}
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="grid grid-cols-1 gap-2">
          <MetricTile label={t('testAcc')} value={fmtMetric(run.metrics.test_accuracy)} help={help('metrics', 'testAcc')} />
          <MetricTile label={t('nFeatures')} value={String(run.metrics.n_features)} help={help('metrics', 'n_features')} />
          <p className="text-xs leading-relaxed text-muted">{t('squatHint')}</p>
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 8.4

const GESTURES = 3;

export function GesturePlayground(props: Base<GestureConfig, GestureMetrics>) {
  const t = useTranslations('Pose');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [lm, setLm] = useState<NormalizedLandmark[] | null>(null);
  const lmRef = useRef<NormalizedLandmark[] | null>(null);
  const [samples, setSamples] = useState<{ lm: NormalizedLandmark[]; cls: number }[]>([]);
  const [result, setResult] = useState<{ accuracy: number; testSize: number } | null>(null);
  const [value, setValue] = useState(50);
  const [control, setControl] = useState(false);
  const counts = Array.from({ length: GESTURES }, (_, c) => samples.filter((s) => s.cls === c).length);
  const live = useMemo(() => {
    if (!lm || samples.length < GESTURES) return null;
    return knnPredict(samples.map((s) => ({ f: handFeatures(s.lm, cfg.normalize), cls: s.cls })), handFeatures(lm, cfg.normalize), cfg.k, GESTURES);
  }, [lm, samples, cfg]);
  const onFrame = useCallback((l: NormalizedLandmark[] | null) => { lmRef.current = l; setLm(l); }, []);
  const cam = useLandmarkCamera(loadHand, onFrame);
  useEffect(() => { setResult(null); }, [cfg]);
  // Gesture 1 raises the slider, gesture 2 lowers it, gesture 3 holds.
  useEffect(() => {
    if (!control || live === null || live === 2) return;
    const id = setTimeout(() => setValue((v) => Math.max(0, Math.min(100, v + (live === 0 ? 2 : -2)))), 50);
    return () => clearTimeout(id);
  }, [control, live, value]);

  const capture = (cls: number) => { if (lmRef.current) { setSamples((s) => [...s, { lm: lmRef.current!, cls }]); setResult(null); } };
  const evaluate = () => {
    const r = gestureAccuracy(samples, cfg, GESTURES);
    setResult(r);
    props.onFinish?.({ test_accuracy: r.accuracy, examples_per_class: Math.max(...counts) });
  };

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_280px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Switch checked={cfg.normalize} onChange={(v) => set('normalize', v)} label={t('normalize')} />
          <Slider label={t('k')} value={cfg.k} min={1} max={15} step={1} onChange={(v) => set('k', v)} locked={isLocked('k')} help={help('fields', 'k')} />
          <p className="text-xs leading-relaxed text-muted">{t('gestureHint')}</p>
          {Array.from({ length: GESTURES }, (_, c) => (
            <button key={c} type="button" className={ghostBtn} disabled={!lm} onClick={() => capture(c)}>{t('capture', { name: t(`gestures.g${c}`), n: counts[c]! })}</button>
          ))}
          <button type="button" className={ghostBtn} disabled={!samples.length} onClick={() => { setSamples([]); setResult(null); }}>{t('clear')}</button>
        </div>
      </Card>
      <Card title={t('camera')}>
        <div className="flex flex-col gap-3">
          <Overlay video={cam.video} lm={lm} edges={HAND_EDGES} />
          <CameraStatus camera={cam.camera} model={cam.model} onStart={cam.start} />
          {live !== null && <p className="text-sm">{t('liveGesture')} <span className="font-medium text-accent">{t(`gestures.g${live}`)}</span></p>}
          <p className="text-xs text-muted">{t('privacy')}</p>
        </div>
      </Card>
      <Card title={t('challenge')}>
        <div className="flex flex-col gap-3">
          <button type="button" className={btn} disabled={counts.some((n) => n < 4)} onClick={evaluate}>{t('evaluate')}</button>
          {counts.some((n) => n < 4) && <p className="text-xs text-muted">{t('needSamples')}</p>}
          {result && <div className="grid grid-cols-2 gap-2">
            <MetricTile label={t('testAcc')} value={fmtMetric(result.accuracy)} help={help('metrics', 'testAcc')} />
            <MetricTile label={t('perClass')} value={String(Math.max(...counts))} help={help('metrics', 'examples_per_class')} />
          </div>}
          <Switch checked={control} onChange={setControl} label={t('controlSlider')} />
          <input type="range" min={0} max={100} value={value} readOnly aria-label={t('handSlider')} className="w-full" />
          <p className="font-mono text-xs text-muted">{value}</p>
        </div>
      </Card>
    </div>
  );
}
