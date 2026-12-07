// Runs Python with Pyodide (FR-C-02). Static file, NOT bundled:
// Pyodide >= 314 requires a module worker, but Turbopack emits classic workers.
// Message types: see src/engine/python/protocol.ts
const PYODIDE_VERSION = '314.0.8';
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

let py = null;
let stdout = [];

async function ensure() {
  if (py) return py;
  const { loadPyodide } = await import(`${INDEX_URL}pyodide.mjs`);
  py = await loadPyodide({ indexURL: INDEX_URL });
  py.setStdout({ batched: (s) => stdout.push(s) });
  py.setStderr({ batched: (s) => stdout.push(s) });
  return py;
}

self.onmessage = async (e) => {
  const req = e.data;
  const t0 = performance.now();
  stdout = [];
  try {
    const p = await ensure();
    let result;
    if (req.type === 'load') {
      if (req.packages.length) await p.loadPackage(req.packages);
    } else if (req.type === 'run') {
      const r = await p.runPythonAsync(req.code);
      result = r && typeof r === 'object' && 'toJs' in r ? r.toJs() : r;
    } else if (req.type === 'bench-binding') {
      // FR-C-06: JS calls the learner's Python function many times (e.g. each gradient-descent step)
      const fn = p.globals.get(req.fn);
      let w = 5;
      for (let i = 0; i < req.calls; i++) w = fn(w, 2 * w, 0.01);
      result = w;
    }
    postMessage({ id: req.id, ok: true, result, stdout: stdout.join('\n'), ms: performance.now() - t0 });
  } catch (err) {
    postMessage({ id: req.id, ok: false, error: String(err), stdout: stdout.join('\n'), ms: performance.now() - t0 });
  }
};
