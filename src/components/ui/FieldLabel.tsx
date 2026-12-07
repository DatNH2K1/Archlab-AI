'use client';
import type { ReactNode } from 'react';
import { type Help, InfoTip } from './InfoTip';
import { useHelp } from './useHelp';

/** Form label with an optional ⓘ tooltip explaining the field. */
export function FieldLabel({ children, locked, htmlId, help }: { children: ReactNode; locked?: boolean; htmlId?: string; help?: Help }) {
  const { infoLabel } = useHelp();
  return (
    <span className="flex min-w-0 items-center gap-1">
      <label htmlFor={htmlId} title={typeof children === 'string' ? children : undefined} className="truncate text-[11px] font-medium tracking-wide text-muted uppercase">{children}</label>
      {help && <span className="shrink-0"><InfoTip help={help} label={infoLabel(String(children))} /></span>}
      {locked && (
        <svg aria-hidden viewBox="0 0 16 16" className="size-3 shrink-0 fill-subtle"><path d="M5 7V5a3 3 0 1 1 6 0v2h.5A1.5 1.5 0 0 1 13 8.5v5a1.5 1.5 0 0 1-1.5 1.5h-7A1.5 1.5 0 0 1 3 13.5v-5A1.5 1.5 0 0 1 4.5 7H5Zm1.5 0h3V5a1.5 1.5 0 0 0-3 0v2Z" /></svg>
      )}
    </span>
  );
}
