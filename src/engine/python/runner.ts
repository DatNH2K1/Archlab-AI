import type { PyRequest, PyResponse } from './protocol';

type Body = PyRequest extends infer R ? (R extends PyRequest ? Omit<R, 'id'> : never) : never;

/**
 * Main-thread manager for the Pyodide worker. GitHub Pages cannot set COOP/COEP, so there is no
 * SharedArrayBuffer and Python cannot be interrupted; a timeout terminates the worker and respawns it.
 */
export class PythonRunner {
  private worker: Worker | null = null;
  private nextId = 1;
  private packages = new Set<string>();

  private spawn(): Worker {
    this.worker ??= new Worker(`${process.env.NEXT_PUBLIC_BASE_PATH ?? ''}/workers/pyodide.worker.mjs`, { type: 'module' });
    return this.worker;
  }

  send(body: Body, timeoutMs = 120_000): Promise<PyResponse> {
    const w = this.spawn();
    const id = this.nextId++;
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        w.terminate();
        this.worker = null;
        this.packages.clear();
        resolve({ id, ok: false, error: 'timeout', stdout: '', ms: timeoutMs });
      }, timeoutMs);
      const onMsg = (e: MessageEvent<PyResponse>) => {
        if (e.data.id !== id) return;
        clearTimeout(timer);
        w.removeEventListener('message', onMsg);
        resolve(e.data);
      };
      w.addEventListener('message', onMsg);
      w.postMessage({ ...body, id });
    });
  }

  async load(packages: string[]) {
    const missing = packages.filter((p) => !this.packages.has(p));
    const r = await this.send({ type: 'load', packages: missing });
    if (r.ok) for (const p of missing) this.packages.add(p);
    return r;
  }

  run(code: string, timeoutMs = 10_000) {
    return this.send({ type: 'run', code }, timeoutMs);
  }

  dispose() {
    this.worker?.terminate();
    this.worker = null;
  }
}
