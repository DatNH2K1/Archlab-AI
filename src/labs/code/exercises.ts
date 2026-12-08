import type { z } from 'zod';
import type { codeExerciseSchema } from './schema';

type Exercise = z.input<typeof codeExerciseSchema>;

const todo = 'raise NotImplementedError("TODO")';

/** 1.1: a line and its mean squared error. */
export const linearRegressionCode: Exercise = {
  language: 'python',
  hints: 2,
  starter: `import numpy as np

def predict(x, w, b):
    """Predictions of the line y = w * x + b for an array x."""
    ${todo}

def mse(y_true, y_pred):
    """Mean of the squared differences."""
    ${todo}
`,
  solution: `import numpy as np

def predict(x, w, b):
    return w * np.asarray(x, dtype=float) + b

def mse(y_true, y_pred):
    d = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(d ** 2))
`,
  tests: [
    { name: 'predict_line', code: `got = predict(np.array([0.0, 1.0, 2.0]), 2.0, 1.0)\nassert close(got, [1, 3, 5]), f"expected [1, 3, 5], got {got}"` },
    { name: 'mse_zero', code: `got = mse([1, 2, 3], [1, 2, 3])\nassert close(got, 0), f"expected 0, got {got}"` },
    { name: 'mse_value', code: `got = mse([0, 0], [1, 3])\nassert close(got, 5), f"expected 5, got {got}"` },
  ],
  hiddenTests: [
    { name: 'mse_negative_errors', code: `got = mse([2, 4, 6], [1, 5, 4])\nassert close(got, 2), f"expected 2, got {got}"` },
    { name: 'predict_negative_slope', code: `got = predict(np.array([-1.0, 3.0]), -0.5, 2.0)\nassert close(got, [2.5, 0.5]), f"expected [2.5, 0.5], got {got}"` },
  ],
};

/** 1.2: the MSE gradient of a line and one descent step. */
export const gradientDescentCode: Exercise = {
  language: 'python',
  hints: 3,
  starter: `import numpy as np

def mse_grad(x, y, w, b):
    """Gradient (dw, db) of mean((w*x + b - y)**2)."""
    ${todo}

def gd_step(w, b, dw, db, lr):
    """One gradient-descent step; returns the new (w, b)."""
    ${todo}
`,
  solution: `import numpy as np

def mse_grad(x, y, w, b):
    x = np.asarray(x, dtype=float)
    err = w * x + b - np.asarray(y, dtype=float)
    return float(2 * np.mean(err * x)), float(2 * np.mean(err))

def gd_step(w, b, dw, db, lr):
    return w - lr * dw, b - lr * db
`,
  tests: [
    { name: 'grad_at_optimum', code: `got = mse_grad([0, 1, 2], [1, 3, 5], 2.0, 1.0)\nassert close(got, [0, 0]), f"expected (0, 0), got {got}"` },
    { name: 'grad_value', code: `got = mse_grad([1, 2], [0, 0], 1.0, 0.0)\nassert close(got, [5, 3]), f"expected (5, 3), got {got}"` },
    { name: 'step_moves_downhill', code: `got = gd_step(1.0, 1.0, 2.0, -4.0, 0.1)\nassert close(got, [0.8, 1.4]), f"expected (0.8, 1.4), got {got}"` },
  ],
  hiddenTests: [
    { name: 'grad_matches_numeric', code: `x = np.array([0.5, -1.0, 2.0, 3.0]); y = np.array([1.0, 0.0, 2.0, -1.0]); w, b, h = 0.3, -0.2, 1e-6
f = lambda w, b: np.mean((w * x + b - y) ** 2)
num = ((f(w + h, b) - f(w - h, b)) / (2 * h), (f(w, b + h) - f(w, b - h)) / (2 * h))
got = mse_grad(x, y, w, b)
assert close(got, num, 1e-4), f"expected {num}, got {got}"` },
    { name: 'descent_converges', code: `x = np.linspace(-1, 1, 20); y = 3 * x - 1; w = b = 0.0
for _ in range(500):
    dw, db = mse_grad(x, y, w, b); w, b = gd_step(w, b, dw, db, 0.3)
assert close([w, b], [3, -1], 1e-3), f"expected w=3, b=-1 after 500 steps, got w={w:.4f}, b={b:.4f}"` },
  ],
};

/** 1.3: momentum and Adam update rules. */
export const optimizersCode: Exercise = {
  language: 'python',
  hints: 3,
  starter: `import numpy as np

def momentum_step(w, v, grad, lr, beta=0.9):
    """v = beta * v + grad; w = w - lr * v. Returns (w, v)."""
    ${todo}

def adam_step(w, m, v, grad, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    """One Adam step at step number t (starting from 1). Returns (w, m, v)."""
    ${todo}
`,
  solution: `import numpy as np

def momentum_step(w, v, grad, lr, beta=0.9):
    v = beta * v + grad
    return w - lr * v, v

def adam_step(w, m, v, grad, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * grad
    v = b2 * v + (1 - b2) * grad ** 2
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    return w - lr * m_hat / (np.sqrt(v_hat) + eps), m, v
`,
  tests: [
    { name: 'momentum_first_step', code: `got = momentum_step(1.0, 0.0, 2.0, 0.1)\nassert close(got, [0.8, 2.0]), f"expected (0.8, 2.0), got {got}"` },
    { name: 'momentum_keeps_velocity', code: `got = momentum_step(1.0, 1.0, 0.0, 0.1, beta=0.5)\nassert close(got, [0.95, 0.5]), f"expected (0.95, 0.5), got {got}"` },
    { name: 'adam_first_step_size', code: `w, m, v = adam_step(0.0, 0.0, 0.0, 5.0, 1, 0.01)\nassert close(w, -0.01, 1e-6), f"Adam's first step should be about -lr = -0.01, got {w}"` },
  ],
  hiddenTests: [
    { name: 'adam_moments', code: `w, m, v = adam_step(1.0, 0.2, 0.3, 2.0, 3, 0.1)
assert close([m, v], [0.38, 0.3037]), f"expected m=0.38, v=0.3037, got m={m}, v={v}"
exp = 1.0 - 0.1 * (0.38 / (1 - 0.9 ** 3)) / (np.sqrt(0.3037 / (1 - 0.999 ** 3)) + 1e-8)
assert close(w, exp), f"expected w={exp}, got {w}"` },
    { name: 'adam_vector', code: `w, m, v = adam_step(np.array([1.0, -1.0]), np.zeros(2), np.zeros(2), np.array([4.0, -0.5]), 1, 0.1)
assert close(w, [0.9, -0.9], 1e-6), f"expected [0.9, -0.9], got {w}"` },
  ],
};

/** 2.1: sigmoid, cross-entropy and its gradient. */
export const logisticRegressionCode: Exercise = {
  language: 'python',
  hints: 3,
  starter: `import numpy as np

def sigmoid(z):
    ${todo}

def bce(y, p, eps=1e-12):
    """Mean binary cross-entropy; clip p to [eps, 1 - eps] first."""
    ${todo}

def logistic_grad(X, y, w, b):
    """Gradient (dw, db) of bce(y, sigmoid(X @ w + b)). X has shape (n, d)."""
    ${todo}
`,
  solution: `import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))

def bce(y, p, eps=1e-12):
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def logistic_grad(X, y, w, b):
    X = np.asarray(X, dtype=float)
    err = sigmoid(X @ w + b) - np.asarray(y, dtype=float)
    return X.T @ err / len(err), float(np.mean(err))
`,
  tests: [
    { name: 'sigmoid_values', code: `got = sigmoid(np.array([0.0, 100.0, -100.0]))\nassert close(got, [0.5, 1, 0]), f"expected [0.5, 1, 0], got {got}"` },
    { name: 'bce_value', code: `got = bce([1, 0], [0.5, 0.5])\nassert close(got, np.log(2)), f"expected ln 2 = 0.6931, got {got}"` },
    { name: 'grad_at_zero', code: `dw, db = logistic_grad(np.array([[1.0, 2.0], [-1.0, 0.0]]), np.array([1, 0]), np.zeros(2), 0.0)
assert close(dw, [-0.5, -0.5]) and close(db, 0), f"expected dw=[-0.5, -0.5], db=0, got dw={dw}, db={db}"` },
  ],
  hiddenTests: [
    { name: 'bce_handles_zero', code: `got = bce([1], [0.0])\nassert np.isfinite(got) and got > 20, f"bce must clip p; got {got}"` },
    { name: 'grad_matches_numeric', code: `rng = np.random.default_rng(0); X = rng.normal(size=(6, 2)); y = (rng.random(6) > 0.5).astype(float)
w = np.array([0.3, -0.7]); b = 0.1; h = 1e-6
f = lambda w, b: bce(y, sigmoid(X @ w + b))
num = [(f(w + h * e, b) - f(w - h * e, b)) / (2 * h) for e in np.eye(2)]
dw, db = logistic_grad(X, y, w, b)
assert close(dw, num, 1e-4), f"expected dw={num}, got {dw}"
assert close(db, (f(w, b + h) - f(w, b - h)) / (2 * h), 1e-4), f"db is off: {db}"` },
  ],
};

/** 2.2: confusion matrix and precision / recall / F1. */
export const precisionRecallCode: Exercise = {
  language: 'python',
  hints: 2,
  starter: `import numpy as np

def confusion(y_true, y_pred):
    """Counts (tp, fp, fn, tn) for labels 0/1, 1 being positive."""
    ${todo}

def precision_recall_f1(y_true, y_pred):
    """Returns (precision, recall, f1); a ratio with a zero denominator is 0."""
    ${todo}
`,
  solution: `import numpy as np

def confusion(y_true, y_pred):
    t = np.asarray(y_true); p = np.asarray(y_pred)
    return int(np.sum((t == 1) & (p == 1))), int(np.sum((t == 0) & (p == 1))), int(np.sum((t == 1) & (p == 0))), int(np.sum((t == 0) & (p == 0)))

def precision_recall_f1(y_true, y_pred):
    tp, fp, fn, _ = confusion(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
`,
  tests: [
    { name: 'confusion_counts', code: `got = tuple(confusion([1, 1, 0, 0, 1], [1, 0, 1, 0, 1]))\nassert got == (2, 1, 1, 1), f"expected (2, 1, 1, 1), got {got}"` },
    { name: 'scores', code: `got = precision_recall_f1([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])\nassert close(got, [2/3, 2/3, 2/3]), f"expected (0.667, 0.667, 0.667), got {got}"` },
  ],
  hiddenTests: [
    { name: 'no_positive_predictions', code: `got = precision_recall_f1([1, 0, 1], [0, 0, 0])\nassert close(got, [0, 0, 0]), f"expected (0, 0, 0) without dividing by zero, got {got}"` },
    { name: 'imbalanced', code: `got = precision_recall_f1([1] + [0] * 9, [1, 1, 1] + [0] * 7)\nassert close(got, [1/3, 1, 0.5]), f"expected (0.333, 1, 0.5), got {got}"` },
  ],
};

/** 2.3: k nearest neighbours by majority vote. */
export const knnCode: Exercise = {
  language: 'python',
  hints: 2,
  starter: `import numpy as np

def knn_predict(X_train, y_train, x, k):
    """Label of point x by majority vote of its k nearest training points (Euclidean).
    On a tie, return the smallest label."""
    ${todo}
`,
  solution: `import numpy as np

def knn_predict(X_train, y_train, x, k):
    d = np.linalg.norm(np.asarray(X_train, dtype=float) - np.asarray(x, dtype=float), axis=1)
    nearest = np.asarray(y_train)[np.argsort(d, kind='stable')[:k]]
    labels, counts = np.unique(nearest, return_counts=True)
    return labels[np.argmax(counts)].item()
`,
  tests: [
    { name: 'k1_nearest', code: `X = np.array([[0, 0], [5, 5]]); y = np.array([0, 1])
got = knn_predict(X, y, [4, 4], 1)
assert got == 1, f"expected 1, got {got}"` },
    { name: 'k3_majority', code: `X = np.array([[0, 0], [0, 1], [1, 0], [3, 3]]); y = np.array([0, 1, 1, 0])
got = knn_predict(X, y, [0.1, 0.1], 3)
assert got == 1, f"expected 1 (two of the three nearest are 1), got {got}"` },
  ],
  hiddenTests: [
    { name: 'tie_smallest_label', code: `X = np.array([[1, 0], [-1, 0]]); y = np.array([2, 1])
got = knn_predict(X, y, [0, 0], 2)
assert got == 1, f"on a tie return the smallest label (1), got {got}"` },
    { name: 'k_equals_n', code: `X = np.array([[0, 0], [9, 9], [8, 8]]); y = np.array([0, 1, 1])
got = knn_predict(X, y, [0, 0], 3)
assert got == 1, f"expected 1, got {got}"` },
  ],
};

/** 2.4: Gini impurity and the best threshold split on one feature. */
export const treesCode: Exercise = {
  language: 'python',
  hints: 3,
  starter: `import numpy as np

def gini(labels):
    """1 - sum of squared class proportions; 0 for an empty list."""
    ${todo}

def best_split(x, y):
    """Threshold t on feature x (split x <= t vs x > t) with the lowest size-weighted Gini.
    Try the midpoints between consecutive distinct sorted values. Returns (t, weighted_gini)."""
    ${todo}
`,
  solution: `import numpy as np

def gini(labels):
    labels = np.asarray(labels)
    if len(labels) == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    p = counts / len(labels)
    return float(1 - np.sum(p ** 2))

def best_split(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y)
    values = np.unique(x)
    best = (None, float('inf'))
    for t in (values[:-1] + values[1:]) / 2:
        left, right = y[x <= t], y[x > t]
        g = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
        if g < best[1]:
            best = (float(t), g)
    return best
`,
  tests: [
    { name: 'gini_pure', code: `got = gini([1, 1, 1])\nassert close(got, 0), f"expected 0, got {got}"` },
    { name: 'gini_half', code: `got = gini([0, 1, 0, 1])\nassert close(got, 0.5), f"expected 0.5, got {got}"` },
    { name: 'split_perfect', code: `t, g = best_split([1, 2, 3, 10, 11, 12], [0, 0, 0, 1, 1, 1])
assert close(t, 6.5) and close(g, 0), f"expected (6.5, 0), got ({t}, {g})"` },
  ],
  hiddenTests: [
    { name: 'gini_three_classes', code: `got = gini([0, 1, 2])\nassert close(got, 2/3), f"expected 0.667, got {got}"` },
    { name: 'split_noisy', code: `t, g = best_split([1, 2, 3, 4, 5], [0, 0, 1, 0, 1])
assert close(t, 2.5) and close(g, 4/15), f"expected (2.5, 0.267), got ({t}, {g})"` },
    { name: 'split_unsorted_duplicates', code: `t, g = best_split([3, 1, 3, 1], [1, 0, 1, 0])
assert close(t, 2) and close(g, 0), f"expected (2.0, 0), got ({t}, {g})"` },
  ],
};

/** 3.3: forward and backward pass of a one-hidden-layer network. */
export const backpropCode: Exercise = {
  language: 'python',
  hints: 3,
  starter: `import numpy as np

def forward(x, W1, b1, W2, b2):
    """x: (d,). Hidden h = tanh(W1 @ x + b1); output p = sigmoid(W2 @ h + b2), a scalar.
    Returns (p, h)."""
    ${todo}

def backward(x, y, W1, b1, W2, b2):
    """Gradients of the cross-entropy loss -(y*log p + (1-y)*log(1-p)).
    Returns a dict with keys 'W1', 'b1', 'W2', 'b2' (same shapes as the parameters)."""
    ${todo}
`,
  solution: `import numpy as np

def forward(x, W1, b1, W2, b2):
    h = np.tanh(W1 @ x + b1)
    p = 1 / (1 + np.exp(-(W2 @ h + b2)))
    return float(p), h

def backward(x, y, W1, b1, W2, b2):
    p, h = forward(x, W1, b1, W2, b2)
    dz2 = p - y
    dz1 = dz2 * W2 * (1 - h ** 2)
    return {'W2': dz2 * h, 'b2': dz2, 'W1': np.outer(dz1, x), 'b1': dz1}
`,
  tests: [
    { name: 'forward_zero_weights', code: `p, h = forward(np.array([1.0, 2.0]), np.zeros((2, 2)), np.zeros(2), np.zeros(2), 0.0)
assert close(p, 0.5) and close(h, [0, 0]), f"expected p=0.5, h=[0, 0], got p={p}, h={h}"` },
    { name: 'forward_value', code: `p, h = forward(np.array([1.0, 0.0]), np.eye(2), np.zeros(2), np.array([1.0, 1.0]), 0.0)
assert close(h, [np.tanh(1), 0]) and close(p, 1 / (1 + np.exp(-np.tanh(1)))), f"got p={p}, h={h}"` },
    { name: 'output_grads', code: `x = np.array([1.0, 0.0]); g = backward(x, 1.0, np.eye(2), np.zeros(2), np.array([1.0, 1.0]), 0.0)
p = 1 / (1 + np.exp(-np.tanh(1)))
assert close(g['b2'], p - 1), f"expected dL/db2 = p - y = {p - 1:.4f}, got {g['b2']}"
assert close(g['W2'], [(p - 1) * np.tanh(1), 0]), f"dL/dW2 is off: {g['W2']}"` },
  ],
  hiddenTests: [
    { name: 'grads_match_numeric', code: `rng = np.random.default_rng(1); x = rng.normal(size=3); y = 0.0
P = {'W1': rng.normal(size=(4, 3)), 'b1': rng.normal(size=4), 'W2': rng.normal(size=4), 'b2': np.array(0.2)}
def loss():
    p, _ = forward(x, P['W1'], P['b1'], P['W2'], float(P['b2']))
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))
g = backward(x, y, P['W1'], P['b1'], P['W2'], float(P['b2']))
for k, arr in P.items():
    num = np.zeros_like(arr, dtype=float)
    for i in np.ndindex(arr.shape):
        old = arr[i]; arr[i] = old + 1e-6; up = loss(); arr[i] = old - 1e-6; down = loss(); arr[i] = old
        num[i] = (up - down) / 2e-6
    assert close(g[k], num, 1e-4), f"dL/d{k} does not match the numeric gradient"` },
  ],
};
