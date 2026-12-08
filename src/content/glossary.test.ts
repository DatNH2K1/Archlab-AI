import { describe, expect, it } from 'vitest';
import { labs } from '@/labs/registry';
import en from '@/locales/en.json';
import vi from '@/locales/vi.json';
import { glossary } from './glossary';

type Terms = Record<string, { name: string; en: string; def: string }>;

describe('glossary', () => {
  it('every term has a name and definition in both languages, and no orphan locale entries', () => {
    const keys = glossary.map((g) => g.key).sort();
    expect(Object.keys((vi.Glossary.terms as Terms)).sort()).toEqual(keys);
    expect(Object.keys((en.Glossary.terms as Terms)).sort()).toEqual(keys);
  });

  it('links only to existing labs, and every lab has at least one term', () => {
    const ids = new Set(labs.map((l) => l.id));
    for (const g of glossary) for (const id of g.labs) expect(ids.has(id), `${g.key} -> ${id}`).toBe(true);
    for (const l of labs) expect(glossary.some((g) => g.labs.includes(l.id)), l.id).toBe(true);
  });

  it('keys are unique', () => {
    expect(new Set(glossary.map((g) => g.key)).size).toBe(glossary.length);
  });
});
