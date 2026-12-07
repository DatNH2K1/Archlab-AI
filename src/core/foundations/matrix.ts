/** A 2×2 matrix [[a, b], [c, d]] acting on column vectors: (x, y) ↦ (a·x + b·y, c·x + d·y). */
export type Mat2 = { a: number; b: number; c: number; d: number };

export const apply = (m: Mat2, [x, y]: [number, number]): [number, number] => [m.a * x + m.b * y, m.c * x + m.d * y];
export const determinant = (m: Mat2) => m.a * m.d - m.b * m.c;
/** Frobenius distance between two matrices: how far the learner's matrix is from the target. */
export const matrixError = (m: Mat2, t: Mat2) => Math.hypot(m.a - t.a, m.b - t.b, m.c - t.c, m.d - t.d);
