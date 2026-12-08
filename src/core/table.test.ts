import { describe as group, expect, it } from 'vitest';
import { describe, fromRows, histogram, pairCorrelation, parseCsv } from './table';

group('table', () => {
  it('parses CSV with quotes, missing values and text columns', () => {
    const t = parseCsv('name,age,city\n"Smith, J",30,Hanoi\nLe,NA,"Da ""Nang"""\nTran,25,\n');
    expect(t.columns.map((c) => [c.name, c.numeric])).toEqual([['name', false], ['age', true], ['city', false]]);
    expect(t.columns[0]!.values).toEqual(['Smith, J', 'Le', 'Tran']);
    expect(t.columns[1]!.values).toEqual([30, null, 25]);
    expect(t.columns[2]!.values).toEqual(['Hanoi', 'Da "Nang"', null]);
  });

  it('detects a semicolon separator', () => {
    expect(parseCsv('a;b\n1;2').columns.map((c) => c.values)).toEqual([[1], [2]]);
  });

  it('rejects a file without rows', () => {
    expect(() => parseCsv('a,b')).toThrow();
  });

  it('describes a numeric column', () => {
    const s = describe({ name: 'x', numeric: true, values: [1, 2, 3, null] });
    expect(s).toMatchObject({ count: 3, missing: 1, mean: 2, std: 1, min: 1, max: 3, distinct: 3 });
  });

  it('histogram counts every value once, split by group', () => {
    const h = histogram([0, 1, 2, 3, 4, null], 2, ['a', 'b', 'a', 'b', 'a', 'a']);
    expect(h.keys).toEqual(['a', 'b']);
    expect(h.counts.flat().reduce((s, v) => s + v, 0)).toBe(5);
    expect(h.counts).toEqual([[1, 1], [2, 1]]);
  });

  it('correlation skips missing pairs', () => {
    expect(pairCorrelation([1, 2, null, 3], [2, 4, 9, 6])).toBeCloseTo(1);
    expect(pairCorrelation([1, 1, 1], [1, 2, 3])).toBeNaN();
  });

  it('builds a table from rows', () => {
    const t = fromRows([{ a: 1, b: 'x' }, { a: 2, b: 'y' }]);
    expect(t.columns.map((c) => c.numeric)).toEqual([true, false]);
  });
});
