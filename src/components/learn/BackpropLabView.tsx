'use client';
import { useTranslations } from 'next-intl';
import { useMemo, useState } from 'react';
import { randomTinyExample, type TinyTrace, traceTiny } from '@/core/backprop';
import type { BackpropLab } from '@/labs/schema';
import { Card } from '../ui/Card';
import { LabShell, type Neighbor, StarTier, useBestStars } from './LabShell';

const STEPS = ['start', 'hidden', 'output', 'loss', 'dOut', 'gradV', 'dHidden', 'gradW', 'update'] as const;
type StepId = (typeof STEPS)[number];
const LAST = STEPS.length - 1;

/** Weights whose gradient sign the learner predicts: output weights v1, v2, then hidden weights w_ji. */
const V_KEYS = ['v1', 'v2'] as const;
const W_KEYS = ['w11', 'w12', 'w21', 'w22'] as const;
type WeightKey = (typeof V_KEYS)[number] | (typeof W_KEYS)[number];
const TOTAL = V_KEYS.length + W_KEYS.length;

const SUB: Record<string, string> = { '1': '₁', '2': '₂' };
const sub = (k: string) => k[0] + [...k.slice(1)].map((c) => SUB[c] ?? c).join('');
const f = (v: number, d = 3) => (v < 0 ? `−${Math.abs(v).toFixed(d)}` : v.toFixed(d));
const p = (v: number, d = 3) => (v < 0 ? `(${f(v, d)})` : f(v, d));

function gradOf(t: TinyTrace, k: WeightKey) {
  if (k === 'v1') return t.dw2[0];
  if (k === 'v2') return t.dw2[1];
  return t.dW1[Number(k[1]) - 1]![Number(k[2]) - 1]!;
}

/** Lab 3.3: walk through one forward and backward pass of a 2-2-1 network, predicting gradient signs before they are shown. */
export function BackpropLabView({ lab, prev, next }: { lab: BackpropLab; prev: Neighbor; next: Neighbor }) {
  const t = useTranslations('Backprop');
  const [attempt, setAttempt] = useState(0);
  const [step, setStep] = useState(0);
  const [guess, setGuess] = useState<Partial<Record<WeightKey, 1 | -1>>>({});
  const [revealed, setRevealed] = useState<{ v: boolean; w: boolean }>({ v: false, w: false });
  const [finished, setFinished] = useState(false);
  const { best, record } = useBestStars(lab.id);

  const ex = useMemo(() => randomTinyExample(lab.seed + attempt), [lab.seed, attempt]);
  const tr = useMemo(() => traceTiny(ex), [ex]);
  const id: StepId = STEPS[step]!;

  const correct = [...V_KEYS, ...W_KEYS].filter((k) => guess[k] !== undefined && Math.sign(gradOf(tr, k)) === guess[k]).length;
  const starsNow = finished ? 1 + (correct >= lab.goodPredictions ? 1 : 0) + (correct === TOTAL ? 1 : 0) : 0;

  const group = id === 'gradV' ? 'v' : id === 'gradW' ? 'w' : null;
  const keys = group === 'v' ? V_KEYS : group === 'w' ? W_KEYS : [];
  const predicting = group !== null && !revealed[group];
  const canCheck = keys.every((k) => guess[k] !== undefined);

  const goNext = () => {
    const s = Math.min(LAST, step + 1);
    setStep(s);
    if (s === LAST && !finished) {
      setFinished(true);
      record(1 + (correct >= lab.goodPredictions ? 1 : 0) + (correct === TOTAL ? 1 : 0));
    }
  };
  const restart = () => {
    setAttempt((a) => a + 1);
    setStep(0);
    setGuess({});
    setRevealed({ v: false, w: false });
    setFinished(false);
  };

  // What the diagram shows at this step.
  const show = {
    hidden: step >= 1,
    output: step >= 2,
    loss: step >= 3,
    dOut: step >= 4,
    gradV: step > 5 || (step === 5 && revealed.v),
    dHidden: step >= 6,
    gradW: step > 7 || (step === 7 && revealed.w),
    update: step === LAST,
  };

  const { net, x, y, lr } = ex;
  const formulas: string[] = (() => {
    switch (id) {
      case 'start':
        return [`x₁ = ${f(x[0], 1)}, x₂ = ${f(x[1], 1)}, y = ${y}`, `w₁₁ = ${f(net.W1[0][0], 1)}, w₁₂ = ${f(net.W1[0][1], 1)}, w₂₁ = ${f(net.W1[1][0], 1)}, w₂₂ = ${f(net.W1[1][1], 1)}`, `v₁ = ${f(net.w2[0], 1)}, v₂ = ${f(net.w2[1], 1)}`];
      case 'hidden':
        return [0, 1].flatMap((j) => {
          const n = SUB[String(j + 1)];
          return [
            `z${n} = w${n}₁·x₁ + w${n}₂·x₂ = ${p(net.W1[j]![0], 1)}·${p(x[0], 1)} + ${p(net.W1[j]![1], 1)}·${p(x[1], 1)} = ${f(tr.z1[j]!)}`,
            `h${n} = tanh(z${n}) = ${f(tr.h[j]!)}`,
          ];
        });
      case 'output':
        return [`z = v₁·h₁ + v₂·h₂ = ${p(net.w2[0], 1)}·${p(tr.h[0])} + ${p(net.w2[1], 1)}·${p(tr.h[1])} = ${f(tr.z2)}`, `ŷ = σ(z) = 1 / (1 + e^(−z)) = ${f(tr.yHat)}`];
      case 'loss':
        return [y === 1 ? `L = −ln(ŷ) = −ln(${f(tr.yHat)}) = ${f(tr.loss)}` : `L = −ln(1 − ŷ) = −ln(${f(1 - tr.yHat)}) = ${f(tr.loss)}`];
      case 'dOut':
        return [`∂L/∂z = ŷ − y = ${f(tr.yHat)} − ${y} = ${f(tr.dz2)}`];
      case 'gradV':
        return revealed.v ? [0, 1].map((j) => `∂L/∂v${SUB[String(j + 1)]} = ∂L/∂z · h${SUB[String(j + 1)]} = ${p(tr.dz2)}·${p(tr.h[j]!)} = ${f(tr.dw2[j]!)}`) : [`∂L/∂vⱼ = ∂L/∂z · hⱼ`];
      case 'dHidden':
        return [0, 1].flatMap((j) => {
          const n = SUB[String(j + 1)];
          return [`∂L/∂h${n} = ∂L/∂z · v${n} = ${p(tr.dz2)}·${p(net.w2[j]!, 1)} = ${f(tr.dh[j]!)}`, `∂L/∂z${n} = ∂L/∂h${n} · (1 − h${n}²) = ${p(tr.dh[j]!)}·${f(1 - tr.h[j]! ** 2)} = ${f(tr.dz1[j]!)}`];
        });
      case 'gradW':
        return revealed.w
          ? W_KEYS.map((k) => {
              const j = Number(k[1]) - 1;
              const i = Number(k[2]) - 1;
              return `∂L/∂${sub(k)} = ∂L/∂z${SUB[k[1]!]} · x${SUB[k[2]!]} = ${p(tr.dz1[j]!)}·${p(x[i]!, 1)} = ${f(tr.dW1[j]![i]!)}`;
            })
          : [`∂L/∂wⱼᵢ = ∂L/∂zⱼ · xᵢ`];
      case 'update':
        return [
          `w ← w − η·∂L/∂w   (η = ${lr})`,
          `v₁: ${f(net.w2[0], 1)} → ${f(tr.next.w2[0])},  v₂: ${f(net.w2[1], 1)} → ${f(tr.next.w2[1])}`,
          `w₁₁: ${f(net.W1[0][0], 1)} → ${f(tr.next.W1[0][0])},  w₁₂: ${f(net.W1[0][1], 1)} → ${f(tr.next.W1[0][1])}`,
          `w₂₁: ${f(net.W1[1][0], 1)} → ${f(tr.next.W1[1][0])},  w₂₂: ${f(net.W1[1][1], 1)} → ${f(tr.next.W1[1][1])}`,
          `L: ${f(tr.loss)} → ${f(tr.nextLoss)}`,
        ];
    }
  })();

  const side = (
    <>
      <ol className="flex flex-wrap gap-2">
        <StarTier tier={1} ok={finished ? true : null}>{t('tier1')}</StarTier>
        <StarTier tier={2} ok={finished ? correct >= lab.goodPredictions : null}>{t('tier2', { n: lab.goodPredictions, total: TOTAL })}</StarTier>
        <StarTier tier={3} ok={finished ? correct === TOTAL : null}>{t('tier3', { total: TOTAL })}</StarTier>
      </ol>
      <p className="flex items-center justify-between rounded-lg bg-canvas px-3 py-2 text-sm">
        <span className="text-muted">{t('score')}</span>
        <span className="font-mono">{correct}/{TOTAL}</span>
      </p>
      {finished && <p className="rounded-lg bg-train/10 px-3 py-2 text-sm font-medium text-train">{t('done', { stars: starsNow })}</p>}
    </>
  );

  return (
    <LabShell lab={lab} totalStars={3} best={best} side={side} prev={prev} next={next} done={best > 0}>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_420px]">
        <Card title={t('network')} aside={<button type="button" onClick={restart} className="rounded-md border border-line px-2.5 py-1 text-xs font-medium text-muted hover:text-ink">{t('newExample')}</button>}>
          <Diagram ex={ex} tr={tr} show={show} active={id} />
          <p className="mt-2 text-center text-xs text-muted">{t('legend')}</p>
        </Card>

        <Card title={t('stepOf', { n: step + 1, total: STEPS.length })}>
          <div className="flex flex-col gap-4">
            <div className="flex gap-1" aria-hidden>
              {STEPS.map((s, i) => <span key={s} className={`h-1 flex-1 rounded-full ${i <= step ? 'bg-accent' : 'bg-line'}`} />)}
            </div>
            <div className="flex flex-col gap-1.5">
              <h3 className="font-semibold">{t(`steps.${id}.title`)}</h3>
              <p className="text-sm leading-relaxed text-ink/85">{t(`steps.${id}.text`)}</p>
            </div>
            <div className="flex flex-col gap-1 rounded-lg bg-canvas px-3 py-2.5 font-mono text-[12.5px] leading-relaxed">
              {formulas.map((l, i) => <span key={i} className="break-words">{l}</span>)}
            </div>

            {group && (
              <div className="flex flex-col gap-2">
                <p className="text-sm font-medium">{predicting ? t('predict') : t('predictResult')}</p>
                <ul className="flex flex-col gap-1.5">
                  {keys.map((k) => {
                    const g = gradOf(tr, k);
                    const ok = Math.sign(g) === guess[k];
                    return (
                      <li key={k} className="flex items-center gap-3 text-sm">
                        <span className="w-16 font-mono">∂L/∂{sub(k)}</span>
                        <div className="flex overflow-hidden rounded-md border border-line" role="radiogroup" aria-label={`∂L/∂${sub(k)}`}>
                          {([1, -1] as const).map((s) => (
                            <button key={s} type="button" role="radio" aria-checked={guess[k] === s} disabled={!predicting}
                              onClick={() => setGuess((gs) => ({ ...gs, [k]: s }))}
                              className={`w-9 py-1 font-mono transition ${guess[k] === s ? 'bg-accent text-white' : 'bg-surface text-muted hover:text-ink'} disabled:cursor-default`}>
                              {s === 1 ? '+' : '−'}
                            </button>
                          ))}
                        </div>
                        {!predicting && <span className={`font-mono text-xs ${ok ? 'text-train' : 'text-test'}`}>{ok ? '✓' : '✗'} {f(g)}</span>}
                      </li>
                    );
                  })}
                </ul>
                {predicting && <p className="text-xs text-muted">{t(group === 'v' ? 'hintV' : 'hintW')}</p>}
              </div>
            )}

            <div className="flex items-center justify-between gap-2">
              <button type="button" onClick={() => setStep((s) => Math.max(0, s - 1))} disabled={step === 0} className="rounded-lg border border-line px-3 py-1.5 text-sm text-muted hover:text-ink disabled:opacity-40">← {t('back')}</button>
              {predicting ? (
                <button type="button" disabled={!canCheck} onClick={() => setRevealed((r) => ({ ...r, [group]: true }))} className="rounded-lg bg-accent px-4 py-1.5 text-sm font-medium text-white disabled:opacity-40">{t('check')}</button>
              ) : step < LAST ? (
                <button type="button" onClick={goNext} className="rounded-lg bg-accent px-4 py-1.5 text-sm font-medium text-white">{t('forward')} →</button>
              ) : (
                <button type="button" onClick={restart} className="rounded-lg bg-accent px-4 py-1.5 text-sm font-medium text-white">{t('newExample')}</button>
              )}
            </div>
          </div>
        </Card>
      </div>
    </LabShell>
  );
}

type Show = Record<'hidden' | 'output' | 'loss' | 'dOut' | 'gradV' | 'dHidden' | 'gradW' | 'update', boolean>;

const IN = [{ x: 70, y: 80 }, { x: 70, y: 240 }];
const HID = [{ x: 320, y: 80 }, { x: 320, y: 240 }];
const OUT = { x: 560, y: 160 };
const R = 30;

/** SVG of the 2-2-1 network: values inside nodes, weights on edges, gradients in color once revealed. */
function Diagram({ ex, tr, show, active }: { ex: ReturnType<typeof randomTinyExample>; tr: TinyTrace; show: Show; active: StepId }) {
  const { net, x, y } = ex;
  const forwardActive = (layer: 'in' | 'hid' | 'out') => (layer === 'hid' && active === 'hidden') || (layer === 'out' && (active === 'output' || active === 'loss'));
  const backActive = (layer: 'hid' | 'out') => (layer === 'out' && active === 'dOut') || (layer === 'hid' && active === 'dHidden');
  const weightNow = (k: WeightKey) => (show.update ? (k[0] === 'v' ? tr.next.w2[Number(k[1]) - 1]! : tr.next.W1[Number(k[1]) - 1]![Number(k[2]) - 1]!) : k[0] === 'v' ? net.w2[Number(k[1]) - 1]! : net.W1[Number(k[1]) - 1]![Number(k[2]) - 1]!);

  const edge = (k: WeightKey, a: { x: number; y: number }, b: { x: number; y: number }, at: number, grad: number | null) => {
    const w = weightNow(k);
    const lx = a.x + (b.x - a.x) * at;
    const ly = a.y + (b.y - a.y) * at;
    const color = grad === null ? 'var(--color-subtle)' : grad >= 0 ? 'var(--color-test)' : 'var(--color-train)';
    return (
      <g key={k}>
        <line x1={a.x + R} y1={a.y} x2={b.x - R} y2={b.y} stroke={color} strokeWidth={1 + Math.min(4, Math.abs(w) * 2)} strokeOpacity={grad === null ? 0.5 : 0.9} />
        <g transform={`translate(${lx} ${ly})`}>
          <rect x={-44} y={-19} width={88} height={grad === null ? 20 : 36} rx={6} className="fill-surface stroke-line" />
          <text y={-5} textAnchor="middle" className="fill-ink font-mono text-[11px]">{sub(k)} = {f(w, show.update ? 3 : 1)}</text>
          {grad !== null && <text y={11} textAnchor="middle" className="font-mono text-[10px]" fill={color}>∂ {f(grad)}</text>}
        </g>
      </g>
    );
  };

  const node = (c: { x: number; y: number }, label: string, value: string | null, hi: 'fwd' | 'back' | null, sub2?: string | null) => (
    <g key={label}>
      <circle cx={c.x} cy={c.y} r={R} className={`${hi === 'fwd' ? 'fill-accent-soft stroke-accent' : hi === 'back' ? 'fill-test/10 stroke-test' : 'fill-surface stroke-line'}`} strokeWidth={hi ? 2 : 1.5} />
      <text x={c.x} y={value ? c.y - 4 : c.y + 4} textAnchor="middle" className="fill-muted text-[11px]">{label}</text>
      {value && <text x={c.x} y={c.y + 12} textAnchor="middle" className="fill-ink font-mono text-[11px] font-semibold">{value}</text>}
      {sub2 && <text x={c.x} y={c.y + R + 16} textAnchor="middle" className="fill-test font-mono text-[10px]">{sub2}</text>}
    </g>
  );

  return (
    <svg viewBox="0 0 640 320" className="w-full" role="img" aria-label="2-2-1 network">
      {W_KEYS.map((k) => {
        const j = Number(k[1]) - 1;
        const i = Number(k[2]) - 1;
        // Labels of the crossing edges sit at different points so they don't overlap.
        const at = i === j ? 0.5 : i === 0 ? 0.3 : 0.7;
        return edge(k, IN[i]!, HID[j]!, at, show.gradW ? tr.dW1[j]![i]! : null);
      })}
      {V_KEYS.map((k, j) => edge(k, HID[j]!, OUT, 0.5, show.gradV ? tr.dw2[j]! : null))}
      {IN.map((c, i) => node(c, `x${SUB[String(i + 1)]}`, f(x[i]!, 1), null))}
      {HID.map((c, j) => node(c, `h${SUB[String(j + 1)]}`, show.hidden ? f(tr.h[j]!) : null, forwardActive('hid') ? 'fwd' : backActive('hid') ? 'back' : null, show.dHidden ? `∂z ${f(tr.dz1[j]!)}` : null))}
      {node(OUT, 'ŷ', show.output ? f(tr.yHat) : null, forwardActive('out') ? 'fwd' : backActive('out') ? 'back' : null, show.dOut ? `∂z ${f(tr.dz2)}` : null)}
      <text x={OUT.x} y={OUT.y - R - 14} textAnchor="middle" className="fill-muted font-mono text-[11px]">y = {y}</text>
      {show.loss && <text x={OUT.x} y={OUT.y + R + 34} textAnchor="middle" className="fill-ink font-mono text-[12px] font-semibold">L = {f(show.update ? tr.nextLoss : tr.loss)}</text>}
    </svg>
  );
}
