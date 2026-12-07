'use client';
import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

export type Help = { term?: string; text: string; tip?: string };

const GAP = 8;
const WIDTH = 272;

/**
 * Small ⓘ button that explains a parameter or metric.
 * Opens on hover, keyboard focus or click (touch); Escape closes. The bubble is portaled to <body>
 * so cards with overflow never clip it, and it flips above the icon when there is no room below.
 */
export function InfoTip({ help, label }: { help: Help; label: string }) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number; above: boolean } | null>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const bubble = useRef<HTMLDivElement>(null);
  const show = open || pinned;

  useLayoutEffect(() => {
    if (!show || !trigger.current) return;
    const place = () => {
      const r = trigger.current!.getBoundingClientRect();
      const h = bubble.current?.offsetHeight ?? 120;
      const above = r.bottom + GAP + h > window.innerHeight && r.top - GAP - h > 0;
      const left = Math.min(Math.max(8, r.left + r.width / 2 - WIDTH / 2), window.innerWidth - WIDTH - 8);
      setPos({ top: above ? r.top - GAP - h : r.bottom + GAP, left, above });
    };
    place();
    window.addEventListener('scroll', place, true);
    window.addEventListener('resize', place);
    return () => {
      window.removeEventListener('scroll', place, true);
      window.removeEventListener('resize', place);
    };
  }, [show]);

  useEffect(() => {
    if (!pinned) return;
    const onDown = (e: PointerEvent) => {
      if (!trigger.current?.contains(e.target as Node) && !bubble.current?.contains(e.target as Node)) setPinned(false);
    };
    document.addEventListener('pointerdown', onDown);
    return () => document.removeEventListener('pointerdown', onDown);
  }, [pinned]);

  return (
    <>
      <button
        ref={trigger}
        type="button"
        aria-label={label}
        aria-describedby={show ? id : undefined}
        aria-expanded={show}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onClick={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setPinned((p) => !p);
        }}
        onKeyDown={(e) => {
          if (e.key === 'Escape') {
            setOpen(false);
            setPinned(false);
          }
        }}
        className={`grid size-3.5 shrink-0 place-items-center rounded-full text-[9px] leading-none font-semibold normal-case transition ${show ? 'bg-accent text-white' : 'bg-line text-muted hover:bg-accent hover:text-white'}`}
      >
        i
      </button>
      {show &&
        createPortal(
          <div
            ref={bubble}
            id={id}
            role="tooltip"
            style={{ top: pos?.top ?? -9999, left: pos?.left ?? -9999, width: WIDTH }}
            className="pointer-events-auto fixed z-50 rounded-lg border border-line bg-raised p-3 text-left text-xs leading-relaxed font-normal tracking-normal text-ink normal-case shadow-xl shadow-black/15 dark:shadow-black/60"
            onMouseEnter={() => setOpen(true)}
            onMouseLeave={() => setOpen(false)}
          >
            {help.term && <div className="mb-1 font-mono text-[10px] text-accent">{help.term}</div>}
            <p>{help.text}</p>
            {help.tip && <p className="mt-2 border-t border-line pt-2 text-muted">💡 {help.tip}</p>}
          </div>,
          document.body,
        )}
    </>
  );
}
