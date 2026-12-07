'use client';
import { type ReactNode, useId } from 'react';
import { FieldLabel } from './FieldLabel';
import type { Help } from './InfoTip';

export { FieldLabel } from './FieldLabel';
export { Select } from './Select';

export function Slider({ label, value, min, max, step, onChange, disabled, locked, format, help }: {
  label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; disabled?: boolean; locked?: boolean; format?: (v: number) => string; help?: Help;
}) {
  const id = useId();
  return (
    <div className="flex flex-col gap-1.5">
      <span className="flex justify-between">
        <FieldLabel locked={locked} htmlId={id} help={help}>{label}</FieldLabel>
        <span className="font-mono text-xs text-ink">{format ? format(value) : value}</span>
      </span>
      <input id={id} type="range" min={min} max={max} step={step} value={value} disabled={disabled || locked} onChange={(e) => onChange(Number(e.target.value))} className="disabled:opacity-50" />
    </div>
  );
}

export function IconButton({ label, onClick, disabled, children, variant = 'ghost', size = 'md' }: {
  label: string; onClick: () => void; disabled?: boolean; children: ReactNode; variant?: 'primary' | 'ghost'; size?: 'md' | 'lg' | 'sm';
}) {
  const sizes = { sm: 'size-6', md: 'size-9', lg: 'size-12' };
  const variants = {
    primary: 'bg-accent text-white shadow-md shadow-accent/30 hover:bg-accent/90',
    ghost: 'border border-line bg-surface text-ink hover:bg-canvas',
  };
  return (
    <button type="button" aria-label={label} title={label} onClick={onClick} disabled={disabled}
      className={`grid shrink-0 place-items-center rounded-full transition disabled:cursor-not-allowed disabled:opacity-40 ${sizes[size]} ${variants[variant]}`}>
      {children}
    </button>
  );
}
