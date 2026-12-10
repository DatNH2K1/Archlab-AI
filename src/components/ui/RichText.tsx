'use client';
import katex from 'katex';
import 'katex/dist/katex.min.css';
import { Fragment, useMemo } from 'react';

/**
 * Plain text with formulas (FR-R-01): paragraphs split on blank lines, `$…$` inline math and `$$…$$` display math
 * rendered by KaTeX. A malformed formula shows its source in red instead of breaking the page.
 */
export function RichText({ text, className = '' }: { text: string; className?: string }) {
  const paragraphs = useMemo(() => text.split('\n\n').map(renderParagraph), [text]);
  return <div className={`flex flex-col gap-3 ${className}`}>{paragraphs.map((p, i) => <Fragment key={i}>{p}</Fragment>)}</div>;
}

const math = (src: string, displayMode: boolean) => katex.renderToString(src, { displayMode, throwOnError: false, output: 'html' });

function renderParagraph(p: string) {
  const display = p.match(/^\$\$([\s\S]+)\$\$$/);
  if (display) return <div className="overflow-x-auto" dangerouslySetInnerHTML={{ __html: math(display[1]!.trim(), true) }} />;
  // Odd pieces after splitting on $ are formulas.
  const parts = p.split(/\$([^$]+)\$/);
  return (
    <p>
      {parts.map((s, i) => (i % 2 ? <span key={i} dangerouslySetInnerHTML={{ __html: math(s, false) }} /> : s))}
    </p>
  );
}
