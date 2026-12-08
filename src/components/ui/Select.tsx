'use client';
import { type KeyboardEvent, useEffect, useId, useRef, useState } from 'react';
import { FieldLabel } from './FieldLabel';
import type { Help } from './InfoTip';

type Props<T extends string | number> = {
  label: string;
  value: T;
  options: readonly T[];
  onChange: (v: T) => void;
  disabled?: boolean;
  locked?: boolean;
  format?: (v: T) => string;
  help?: Help;
  /** Keeps the label for screen readers only, for compact pickers such as card headers. */
  hideLabel?: boolean;
};

/**
 * Custom select following the WAI-ARIA listbox pattern:
 * Enter/Space/ArrowDown opens, arrows move, Home/End jump, Enter selects, Escape/Tab closes,
 * typing a letter jumps to the next matching option.
 */
export function Select<T extends string | number>({ label, value, options, onChange, disabled, locked, format, help, hideLabel }: Props<T>) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const text = (v: T) => (format ? format(v) : String(v));
  const isDisabled = disabled || locked;
  const selectedIndex = Math.max(0, options.indexOf(value));

  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('pointerdown', onDown);
    return () => document.removeEventListener('pointerdown', onDown);
  }, [open]);

  useEffect(() => {
    if (open) list.current?.children[active]?.scrollIntoView({ block: 'nearest' });
  }, [open, active]);

  const openList = () => {
    if (isDisabled) return;
    setActive(selectedIndex);
    setOpen(true);
  };

  const choose = (i: number) => {
    const v = options[i];
    if (v !== undefined && v !== value) onChange(v);
    setOpen(false);
    button.current?.focus();
  };

  const onKeyDown = (e: KeyboardEvent) => {
    if (isDisabled) return;
    if (!open) {
      if (['Enter', ' ', 'ArrowDown', 'ArrowUp'].includes(e.key)) {
        e.preventDefault();
        openList();
      }
      return;
    }
    const last = options.length - 1;
    const moves: Record<string, () => void> = {
      ArrowDown: () => setActive((i) => Math.min(last, i + 1)),
      ArrowUp: () => setActive((i) => Math.max(0, i - 1)),
      Home: () => setActive(0),
      End: () => setActive(last),
      Enter: () => choose(active),
      ' ': () => choose(active),
      Escape: () => {
        setOpen(false);
        button.current?.focus();
      },
    };
    if (moves[e.key]) {
      e.preventDefault();
      moves[e.key]!();
    } else if (e.key === 'Tab') {
      setOpen(false);
    } else if (e.key.length === 1) {
      const k = e.key.toLowerCase();
      const n = options.length;
      for (let s = 1; s <= n; s++) {
        const i = (active + s) % n;
        if (text(options[i]!).toLowerCase().startsWith(k)) {
          setActive(i);
          break;
        }
      }
    }
  };

  return (
    <div ref={root} className="relative flex min-w-0 flex-col gap-1.5">
      {hideLabel
        ? <label htmlFor={`${id}-btn`} className="sr-only">{label}</label>
        : <FieldLabel locked={locked} htmlId={`${id}-btn`} help={help}>{label}</FieldLabel>}
      <button
        ref={button}
        id={`${id}-btn`}
        type="button"
        role="combobox"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={`${id}-list`}
        aria-activedescendant={open ? `${id}-opt-${active}` : undefined}
        aria-disabled={isDisabled}
        onClick={() => (open ? setOpen(false) : openList())}
        onKeyDown={onKeyDown}
        className={`flex h-9 items-center justify-between gap-2 rounded-lg border bg-surface px-2.5 text-left text-sm shadow-sm transition outline-none
          ${open ? 'border-accent ring-2 ring-accent/20' : 'border-line hover:border-subtle'}
          focus-visible:border-accent focus-visible:ring-2 focus-visible:ring-accent/20
          ${isDisabled ? 'cursor-not-allowed bg-canvas text-subtle hover:border-line' : 'text-ink'}`}
      >
        <span className="truncate">{text(value)}</span>
        <svg viewBox="0 0 20 20" className={`size-4 shrink-0 fill-muted transition ${open ? 'rotate-180' : ''}`} aria-hidden>
          <path d="M5.5 7.5 10 12l4.5-4.5z" />
        </svg>
      </button>
      {open && (
        <ul
          ref={list}
          id={`${id}-list`}
          role="listbox"
          aria-labelledby={`${id}-btn`}
          className="absolute top-full z-30 mt-1 max-h-60 w-full min-w-max overflow-auto rounded-lg border border-line bg-raised p-1 shadow-lg shadow-black/10 dark:shadow-black/50"
        >
          {options.map((o, i) => {
            const selected = o === value;
            return (
              <li
                key={String(o)}
                id={`${id}-opt-${i}`}
                role="option"
                aria-selected={selected}
                onPointerEnter={() => setActive(i)}
                onPointerDown={(e) => e.preventDefault()}
                onClick={() => choose(i)}
                className={`flex cursor-pointer items-center justify-between gap-3 rounded-md px-2.5 py-1.5 text-sm ${i === active ? 'bg-accent-soft text-accent' : 'text-ink'}`}
              >
                <span>{text(o)}</span>
                {selected && (
                  <svg viewBox="0 0 20 20" className="size-4 fill-none stroke-current" strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                    <path d="m5 10.5 3 3 7-7" />
                  </svg>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
