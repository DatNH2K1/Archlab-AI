'use client';
import { useMemo } from 'react';
import { type DatasetName, generate2D } from '@/core/data';
import { createRng } from '@/core/random';
import { classColor } from '../viz/colors';

const names: DatasetName[] = ['circle', 'xor', 'gauss', 'spiral'];

export function DatasetPicker({ value, onChange, disabled, label }: { value: DatasetName; onChange: (d: DatasetName) => void; disabled?: boolean; label: (d: DatasetName) => string }) {
  const previews = useMemo(() => Object.fromEntries(names.map((n) => [n, generate2D(n, 80, 0.05, createRng(9))])), []);
  return (
    <div className="grid grid-cols-4 gap-2">
      {names.map((n) => {
        const active = n === value;
        return (
          <button key={n} type="button" disabled={disabled} onClick={() => onChange(n)} title={label(n)}
            className={`flex flex-col items-center gap-1 rounded-lg p-1 transition disabled:cursor-not-allowed ${active ? 'bg-accent-soft ring-2 ring-accent' : 'hover:bg-canvas'} ${disabled && !active ? 'opacity-40' : ''}`}>
            <svg viewBox="0 0 48 48" className="size-11 rounded-md border border-line bg-surface">
              {previews[n]!.map((p, i) => <circle key={i} cx={round2(((p.x1 + 6) / 12) * 48)} cy={round2(48 - ((p.x2 + 6) / 12) * 48)} r={1.4} fill={classColor(p.y)} />)}
            </svg>
            <span className="text-[10px] text-muted">{label(n)}</span>
          </button>
        );
      })}
    </div>
  );
}

// Server (Node) and browser Math can differ in the last float digit; round so SSR markup hydrates cleanly.
const round2 = (v: number) => Math.round(v * 100) / 100;
