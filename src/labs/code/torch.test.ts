import { execFileSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';
import { predict } from '@/core/nn';
import type { NN2DConfig } from '@/engine/config';
import { runExport } from '@/engine/mlops';
import { type TorchText, torchExportNotebook, torchTrainingNotebook } from './torch';

const hasTorch = (() => {
  try {
    execFileSync('python3', ['-c', 'import numpy, torch'], { stdio: 'ignore' });
    return true;
  } catch {
    return false;
  }
})();

const hasOnnx = hasTorch && (() => {
  try {
    execFileSync('python3', ['-c', 'import onnx'], { stdio: 'ignore' });
    return true;
  } catch {
    return false;
  }
})();

const text: TorchText = { title: 'T', intro: 'I', data: 'D', model: 'M', train: 'Tr', weights: 'W', check: 'C', onnx: 'O' };
const codeCells = (nb: { cells: { cell_type: string; source: string[] }[] }) => nb.cells.filter((c) => c.cell_type === 'code').map((c) => c.source.join(''));
const run = (src: string[]) => execFileSync('python3', ['-'], { input: src.join('\n\n'), encoding: 'utf8' });

const cfg: NN2DConfig = {
  dataset: 'circle', numPoints: 200, noise: 0.1, trainRatio: 0.5, features: ['x1', 'x2', 'x1sq'], hiddenLayers: [4, 2], activation: 'tanh',
  optimizer: 'adam', learningRate: 0.03, regularization: 'l2', regRate: 0.001, batchSize: 10, epochs: 5, init: 'auto',
};

describe.skipIf(!hasTorch)('PyTorch notebooks', () => {
  it('export: the rebuilt torch model predicts what the browser model predicts', { timeout: 60_000 }, () => {
    for (const precision of ['float32', 'int8'] as const) {
      const r = runExport({ width: 3, precision }, 5);
      const samples = r.test.slice(0, 8).map((p) => ({ x: [p.x1, p.x2], p: predict(r.exported, [p.x1, p.x2]) }));
      // The last cell saves to ONNX and needs the onnx package; it runs in a temporary folder.
      const cells = codeCells(torchExportNotebook(r.exported, samples, text));
      const out = run(hasOnnx ? ['import os, tempfile; os.chdir(tempfile.mkdtemp())', ...cells] : cells.slice(0, -1));
      expect(out).toContain('max difference');
      if (hasOnnx) expect(out).toContain('saved model.pt and model.onnx');
    }
  });

  it('training: runs on every dataset, optimizer and regularization', { timeout: 120_000 }, () => {
    for (const [dataset, optimizer, regularization] of [['circle', 'adam', 'l2'], ['xor', 'sgd', 'none'], ['gauss', 'momentum', 'l1'], ['spiral', 'adam', 'none']] as const) {
      const out = run(codeCells(torchTrainingNotebook({ ...cfg, dataset, optimizer, regularization }, text)));
      expect(out, dataset).toMatch(/epoch 5: test accuracy \d\.\d{3}/);
    }
  });
});
