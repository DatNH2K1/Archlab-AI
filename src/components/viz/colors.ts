import { cssVar } from '../theme/ThemeProvider';

export type Rgb = [number, number, number];
export type HeatPalette = { neg: Rgb; mid: Rgb; pos: Rgb };

function hexToRgb(hex: string): Rgb {
  const h = hex.replace('#', '');
  const n = Number.parseInt(h.length === 3 ? h.replace(/./g, (c) => c + c) : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Current theme's heatmap palette, read from CSS variables (canvas cannot use CSS colors directly). */
export function readHeatPalette(): HeatPalette {
  return { neg: hexToRgb(cssVar('--c-neg')), mid: hexToRgb(cssVar('--c-heat-mid')), pos: hexToRgb(cssVar('--c-pos')) };
}

/** Diverging neg → mid → pos scale for v in [-1, 1]. */
export function diverging(v: number, p: HeatPalette, intensity = 0.85): Rgb {
  const t = Math.max(-1, Math.min(1, v)) * intensity;
  const end = t < 0 ? p.neg : p.pos;
  const a = Math.abs(t);
  return [p.mid[0] + (end[0] - p.mid[0]) * a, p.mid[1] + (end[1] - p.mid[1]) * a, p.mid[2] + (end[2] - p.mid[2]) * a];
}

export const classColor = (y: number) => (y ? 'var(--color-pos)' : 'var(--color-neg)');
