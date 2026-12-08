import type { ReactNode } from 'react';

export function Card({ title, aside, children, className = '' }: { title?: ReactNode; aside?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`flex flex-col rounded-xl border border-line bg-surface shadow-[0_1px_2px_rgba(16,24,40,0.04)] ${className}`}>
      {title && (
        <header className="flex items-center justify-between border-b border-line px-4 py-2.5">
          <h2 className="text-[11px] font-semibold tracking-wider text-muted uppercase">{title}</h2>
          {aside}
        </header>
      )}
      <div className="flex-1 p-4">{children}</div>
    </section>
  );
}
