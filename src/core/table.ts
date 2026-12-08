/** A small column-oriented table for the Data Lab (FR-D-01, FR-D-03). Missing cells are null. */
export type Cell = number | string | null;
export type Column = { name: string; values: Cell[]; numeric: boolean };
export type Table = { columns: Column[] };

const MISSING = new Set(['', 'na', 'nan', 'null', 'none', '?']);

/** Splits one CSV line, honouring double-quoted fields ("a,b" and "" escapes). */
function splitLine(line: string, sep: string) {
  const out: string[] = [];
  let cur = '';
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i]!;
    if (quoted) {
      if (ch === '"' && line[i + 1] === '"') { cur += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cur += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === sep) { out.push(cur); cur = ''; }
    else cur += ch;
  }
  out.push(cur);
  return out.map((s) => s.trim());
}

/** Parses CSV text with a header row; the separator is `,` or `;`, whichever the header uses more. */
export function parseCsv(text: string, maxRows = 5000): Table {
  const lines = text.replace(/^﻿/, '').split(/\r?\n/).filter((l) => l.trim() !== '');
  if (lines.length < 2) throw new Error('need a header and at least one row');
  const sep = (lines[0]!.match(/;/g)?.length ?? 0) > (lines[0]!.match(/,/g)?.length ?? 0) ? ';' : ',';
  const header = splitLine(lines[0]!, sep).map((h, i) => h || `col${i + 1}`);
  const raw = lines.slice(1, maxRows + 1).map((l) => splitLine(l, sep));
  return {
    columns: header.map((name, j) => {
      const cells = raw.map((r) => r[j] ?? '');
      const present = cells.filter((c) => !MISSING.has(c.toLowerCase()));
      const numeric = present.length > 0 && present.every((c) => Number.isFinite(Number(c)));
      return {
        name,
        numeric,
        values: cells.map((c) => (MISSING.has(c.toLowerCase()) ? null : numeric ? Number(c) : c)),
      };
    }),
  };
}

/** Builds a table from row objects (all keys of the first row). */
export function fromRows(rows: Record<string, Cell>[]): Table {
  const names = Object.keys(rows[0] ?? {});
  return {
    columns: names.map((name) => {
      const values = rows.map((r) => r[name] ?? null);
      return { name, values, numeric: values.every((v) => v === null || typeof v === 'number') };
    }),
  };
}

export type Summary = { count: number; missing: number; mean: number; std: number; min: number; max: number; distinct: number };

/** Descriptive statistics of a column; numeric fields are NaN for a text column. */
export function describe(col: Column): Summary {
  const present = col.values.filter((v): v is number | string => v !== null);
  const distinct = new Set(present).size;
  const nums = col.numeric ? (present as number[]) : [];
  const n = nums.length;
  const mean = n ? nums.reduce((s, v) => s + v, 0) / n : NaN;
  const std = n > 1 ? Math.sqrt(nums.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1)) : NaN;
  return {
    count: present.length,
    missing: col.values.length - present.length,
    mean,
    std,
    min: n ? Math.min(...nums) : NaN,
    max: n ? Math.max(...nums) : NaN,
    distinct,
  };
}

/** Equal-width histogram over the non-missing values; `groups` splits each bin's count by a label per row. */
export function histogram(values: Cell[], bins: number, groups?: Cell[]) {
  const idx = values.map((v, i) => [v, i] as const).filter((p): p is readonly [number, number] => typeof p[0] === 'number');
  const keys = groups ? [...new Set(idx.map(([, i]) => String(groups[i])))].sort() : ['all'];
  if (!idx.length) return { edges: [] as number[], counts: [] as number[][], keys };
  const lo = Math.min(...idx.map(([v]) => v));
  const hi = Math.max(...idx.map(([v]) => v));
  const w = (hi - lo) / bins || 1;
  const counts = Array.from({ length: bins }, () => keys.map(() => 0));
  for (const [v, i] of idx) {
    const b = Math.min(bins - 1, Math.floor((v - lo) / w));
    counts[b]![groups ? keys.indexOf(String(groups[i])) : 0]!++;
  }
  return { edges: Array.from({ length: bins + 1 }, (_, i) => lo + i * w), counts, keys };
}

/** Pearson correlation over rows where both cells are numbers; NaN with fewer than two such rows. */
export function pairCorrelation(a: Cell[], b: Cell[]) {
  const xs: number[] = [];
  const ys: number[] = [];
  a.forEach((v, i) => {
    const w = b[i];
    if (typeof v === 'number' && typeof w === 'number') { xs.push(v); ys.push(w); }
  });
  const n = xs.length;
  if (n < 2) return NaN;
  const mx = xs.reduce((s, v) => s + v, 0) / n;
  const my = ys.reduce((s, v) => s + v, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (xs[i]! - mx) * (ys[i]! - my);
    sxx += (xs[i]! - mx) ** 2;
    syy += (ys[i]! - my) ** 2;
  }
  return sxx && syy ? sxy / Math.sqrt(sxx * syy) : NaN;
}
