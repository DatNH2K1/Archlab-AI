'use client';
import { useEffect, useRef } from 'react';
import { useTheme } from '../theme/ThemeProvider';
import { diverging, readHeatPalette } from './colors';

/** Draws a square grid of values (already mapped to [-1, 1]) scaled up with smoothing. */
export function Heatmap({ values, size, className = '', intensity }: { values: ArrayLike<number> | null; size: number; className?: string; intensity?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { resolved } = useTheme();
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (!ctx || !values) return;
    const palette = readHeatPalette();
    const n = Math.round(Math.sqrt(values.length));
    const img = new ImageData(n, n);
    for (let i = 0; i < values.length; i++) {
      const [r, g, b] = diverging(values[i]!, palette, intensity);
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    const tmp = new OffscreenCanvas(n, n);
    tmp.getContext('2d')!.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.clearRect(0, 0, size, size);
    ctx.drawImage(tmp, 0, 0, size, size);
    // `resolved` re-runs the draw when the theme changes.
  }, [values, size, intensity, resolved]);
  return <canvas ref={ref} width={size} height={size} className={className} style={{ width: size, height: size }} />;
}
