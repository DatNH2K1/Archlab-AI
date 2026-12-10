import type { MLP } from '@/core/nn';
import type { NN2DConfig } from '@/engine/config';
import { type Cell, code, md, notebookShell } from './notebook';

/** Localized text placed around the code cells of an exported PyTorch notebook. */
export type TorchText = {
  title: string;
  intro: string;
  data: string;
  model: string;
  train: string;
  weights: string;
  check: string;
  onnx: string;
};

const torchAct = { relu: 'nn.ReLU()', tanh: 'nn.Tanh()', sigmoid: 'nn.Sigmoid()', linear: 'nn.Identity()' } as const;

/** NumPy expression of each input feature of the 2D playgrounds. */
const featureExpr = { x1: 'x1', x2: 'x2', x1sq: 'x1 ** 2', x2sq: 'x2 ** 2', x1x2: 'x1 * x2', sinx1: 'np.sin(x1)', sinx2: 'np.sin(x2)' } as const;
export type FeatureName = keyof typeof featureExpr;

/** Python generators close to the playground datasets (the browser uses its own seeded RNG, so points differ). */
const datasetCode = {
  circle: `r = np.where(np.arange(n) < n // 2, rng.uniform(0, 2.5, n), rng.uniform(3.5, 5, n))
a = rng.uniform(0, 2 * np.pi, n)
x1 = r * np.cos(a) + rng.normal(0, noise * 1.5, n)
x2 = r * np.sin(a) + rng.normal(0, noise * 1.5, n)
y = (np.arange(n) < n // 2).astype(np.float32)`,
  xor: `x1 = rng.uniform(-5, 5, n); x2 = rng.uniform(-5, 5, n)
x1 += np.where(x1 > 0, 0.3, -0.3); x2 += np.where(x2 > 0, 0.3, -0.3)
y = (x1 * x2 >= 0).astype(np.float32)
x1 += rng.normal(0, noise * 1.5, n); x2 += rng.normal(0, noise * 1.5, n)`,
  gauss: `pos = np.arange(n) < n // 2
c = np.where(pos, 2.0, -2.0); s = (1 + noise * 2) * 0.6
x1 = c + rng.normal(0, s, n); x2 = c + rng.normal(0, s, n)
y = pos.astype(np.float32)`,
  spiral: `half = n // 2
i = np.tile(np.arange(half), 2) / half
delta = np.repeat([0.0, np.pi], half)
r = i * 5; t = 1.75 * i * 2 * np.pi + delta
x1 = r * np.sin(t) + rng.normal(0, noise * 1.5, 2 * half)
x2 = r * np.cos(t) + rng.normal(0, noise * 1.5, 2 * half)
y = np.repeat([1.0, 0.0], half).astype(np.float32)`,
} as const;

/** The model as a torch nn.Sequential, layer sizes and activations as in the browser. */
export function sequentialCode(sizes: number[], hidden: keyof typeof torchAct) {
  const layers: string[] = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    layers.push(`nn.Linear(${sizes[l]}, ${sizes[l + 1]})`);
    layers.push(l < sizes.length - 2 ? torchAct[hidden] : 'nn.Sigmoid()');
  }
  return `model = nn.Sequential(\n${layers.map((s) => `    ${s},`).join('\n')}\n)\nprint(model)`;
}

const fmt = (v: number) => Number(v.toPrecision(8)).toString();
const matrix = (W: ArrayLike<number>, rows: number, cols: number) =>
  `[${Array.from({ length: rows }, (_, r) => `[${Array.from({ length: cols }, (_, c) => fmt(W[r * cols + c]!)).join(', ')}]`).join(', ')}]`;

/**
 * Notebook that trains the 2D playground's network in PyTorch: same features, layers, activation, optimizer,
 * learning rate, batch size and epochs (FR-C-10).
 */
export function torchTrainingNotebook(cfg: NN2DConfig, text: TorchText) {
  const opt = { sgd: `torch.optim.SGD(model.parameters(), lr=${cfg.learningRate})`, momentum: `torch.optim.SGD(model.parameters(), lr=${cfg.learningRate}, momentum=0.9)`, adam: `torch.optim.Adam(model.parameters(), lr=${cfg.learningRate})` }[cfg.optimizer];
  const reg = cfg.regularization === 'none' ? '0' : cfg.regularization === 'l2' ? `${cfg.regRate} * sum((p ** 2).sum() for n, p in model.named_parameters() if n.endswith('weight'))` : `${cfg.regRate} * sum(p.abs().sum() for n, p in model.named_parameters() if n.endswith('weight'))`;
  const cells: Cell[] = [
    md(`# ${text.title}\n\n${text.intro}`),
    code('import numpy as np\nimport torch\nfrom torch import nn\n\ntorch.manual_seed(0)\nrng = np.random.default_rng(0)'),
    md(`## ${text.data}`),
    code(`n, noise, train_ratio = ${cfg.numPoints}, ${cfg.noise}, ${cfg.trainRatio}
${datasetCode[cfg.dataset]}
X = np.stack([${cfg.features.map((f) => featureExpr[f]).join(', ')}], axis=1).astype(np.float32)
idx = rng.permutation(len(y)); k = round(len(y) * train_ratio)
X_train, y_train = torch.tensor(X[idx[:k]]), torch.tensor(y[idx[:k]]).unsqueeze(1)
X_test, y_test = torch.tensor(X[idx[k:]]), torch.tensor(y[idx[k:]]).unsqueeze(1)`),
    md(`## ${text.model}`),
    code(sequentialCode([cfg.features.length, ...cfg.hiddenLayers, 1], cfg.activation)),
    md(`## ${text.train}`),
    code(`optimizer = ${opt}
loss_fn = nn.BCELoss()
batch_size, epochs = ${cfg.batchSize}, ${cfg.epochs}
for epoch in range(epochs):
    perm = torch.randperm(len(X_train))
    for s in range(0, len(X_train), batch_size):
        b = perm[s:s + batch_size]
        loss = loss_fn(model(X_train[b]), y_train[b]) + ${reg}
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    if (epoch + 1) % max(1, epochs // 10) == 0:
        with torch.no_grad():
            acc = ((model(X_test) >= 0.5).float() == y_test).float().mean().item()
        print(f"epoch {epoch + 1}: test accuracy {acc:.3f}")`),
  ];
  return notebookShell(cells);
}

/**
 * Notebook that rebuilds a trained browser model in PyTorch from its exported weights, checks that it predicts the
 * same as the browser on sample points, and saves it as a state dict and ONNX.
 */
export function torchExportNotebook(net: MLP, samples: { x: number[]; p: number }[], text: TorchText, features: FeatureName[] = ['x1', 'x2']) {
  const sizes = [net.layers[0]!.nIn, ...net.layers.map((l) => l.nOut)];
  const state = net.layers.map((l, i) => `    "${i * 2}.weight": torch.tensor(${matrix(l.W, l.nOut, l.nIn)}),\n    "${i * 2}.bias": torch.tensor([${Array.from(l.b, fmt).join(', ')}]),`).join('\n');
  const cells: Cell[] = [
    md(`# ${text.title}\n\n${text.intro}`),
    code('import numpy as np\nimport torch\nfrom torch import nn'),
    md(`## ${text.model}`),
    code(sequentialCode(sizes, net.hiddenActivation as keyof typeof torchAct)),
    md(`## ${text.weights}`),
    code(`state = {\n${state}\n}\nmodel.load_state_dict(state)\nmodel.eval()`),
    md(`## ${text.check}`),
    code(`# Inputs: ${features.join(', ')}. Expected: what the browser model predicted for each point.
X = torch.tensor(${JSON.stringify(samples.map((s) => s.x.map((v) => Number(v.toFixed(6)))))}, dtype=torch.float32)
expected = torch.tensor(${JSON.stringify(samples.map((s) => Number(s.p.toFixed(6))))}).unsqueeze(1)
with torch.no_grad():
    got = model(X)
print("max difference:", (got - expected).abs().max().item())
assert torch.allclose(got, expected, atol=1e-4), "PyTorch and the browser disagree"`),
    md(`## ${text.onnx}`),
    code(`torch.save(model.state_dict(), "model.pt")
torch.onnx.export(model, X[:1], "model.onnx", input_names=["x"], output_names=["p"], dynamic_axes={"x": {0: "batch"}})
print("saved model.pt and model.onnx")`),
  ];
  return notebookShell(cells);
}
