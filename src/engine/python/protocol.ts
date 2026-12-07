/** Message protocol for public/workers/pyodide.worker.mjs. */
export type PyRequest =
  | { id: number; type: 'load'; packages: string[] }
  | { id: number; type: 'run'; code: string }
  | { id: number; type: 'bench-binding'; fn: string; calls: number };

export type PyResponse = { id: number; ok: boolean; result?: unknown; stdout: string; error?: string; ms: number };
