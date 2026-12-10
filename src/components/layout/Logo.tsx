/** The ArchLab AI mark: a tiny neural network (2-3-1 nodes, fully connected). */
export const LogoMark = ({ className }: { className?: string }) => (
  <svg viewBox="0 0 64 64" className={className ?? 'size-7'} aria-hidden="true">
    <g strokeWidth="3" strokeLinecap="round" className="stroke-accent/60">
      <path d="M14 22 32 14M14 22 32 32M14 22 32 50M14 42 32 14M14 42 32 32M14 42 32 50M32 14 50 32M32 32 50 32M32 50 50 32" />
    </g>
    <g className="fill-accent">
      <circle cx="14" cy="22" r="6" />
      <circle cx="14" cy="42" r="6" />
      <circle cx="32" cy="14" r="6" />
      <circle cx="32" cy="32" r="6" />
      <circle cx="32" cy="50" r="6" />
    </g>
    <circle cx="50" cy="32" r="7" className="fill-pos" />
  </svg>
);

/** The logo with the app name. */
export const Logo = () => (
  <span className="flex items-center gap-2">
    <LogoMark />
    <span className="text-lg font-bold tracking-tight">
      ArchLab <span className="text-accent">AI</span>
    </span>
  </span>
);
