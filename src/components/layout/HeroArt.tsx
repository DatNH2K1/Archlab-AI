import { generate2D } from '@/core/data';
import { createRng } from '@/core/random';

/** Decorative spiral dataset rendered at build time. */
export function HeroArt() {
  const pts = generate2D('spiral', 260, 0.08, createRng(3));
  const px = (v: number) => ((v + 6) / 12) * 360;
  return (
    <svg viewBox="0 0 360 360" className="h-full w-full" aria-hidden>
      <defs>
        <radialGradient id="hero-pos" cx="35%" cy="35%" r="70%">
          <stop offset="0%" stopColor="var(--color-pos)" stopOpacity="0.22" />
          <stop offset="100%" stopColor="var(--color-pos)" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="hero-neg" cx="70%" cy="70%" r="70%">
          <stop offset="0%" stopColor="var(--color-neg)" stopOpacity="0.22" />
          <stop offset="100%" stopColor="var(--color-neg)" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width="360" height="360" rx="24" fill="url(#hero-pos)" />
      <rect width="360" height="360" rx="24" fill="url(#hero-neg)" />
      {pts.map((p, i) => (
        <circle key={i} cx={px(p.x1)} cy={360 - px(p.x2)} r={3.6} fill={p.y ? 'var(--color-pos)' : 'var(--color-neg)'} stroke="var(--c-point-ring)" strokeWidth={1} />
      ))}
    </svg>
  );
}
