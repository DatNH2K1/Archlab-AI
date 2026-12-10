import type { Pipeline, runPipeline } from '@/engine/pipeline';
import { type Cell, code, md, notebookShell } from './notebook';

export type SklearnText = { title: string; intro: string; data: string; pipeline: string; evaluate: string };

const py = (v: unknown) => JSON.stringify(v);

/**
 * The learner's pipeline as an sklearn Pipeline in a notebook (FR-C-10). The data is embedded as CSV so the notebook
 * runs on its own; scores can differ slightly from the browser, whose models are simpler re-implementations.
 */
export function sklearnNotebook(p: Pipeline, run: ReturnType<typeof runPipeline>, text: SklearnText) {
  const ds = run.dataset;
  const cols = [...ds.numeric, ...ds.categorical, ds.target];
  const csv = [cols.join(','), ...ds.rows.map((r) => cols.map((c) => r[c] ?? '').join(','))].join('\n');
  const has = (k: string) => p.steps.some((s) => s.kind === k);

  const prep: string[] = [];
  if (!has('impute')) prep.push('X = X.dropna()  # no imputer: rows with a missing value are dropped');
  if (!has('onehot') && ds.categorical.length) prep.push(`X = X.drop(columns=${py(ds.categorical)})  # no encoder: text columns are dropped`);

  const num = 'make_column_selector(dtype_include="number")';
  const steps = p.steps.map((s, i) => {
    const name = `${s.kind}${i + 1}`;
    if (s.kind === 'impute') return `("${name}", ColumnTransformer([("num", SimpleImputer(strategy="${s.strategy}"), ${num})], remainder="passthrough", verbose_feature_names_out=False))`;
    if (s.kind === 'onehot') return `("${name}", ColumnTransformer([("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), make_column_selector(dtype_include=object))], remainder="passthrough", verbose_feature_names_out=False))`;
    if (s.kind === 'scale') return `("${name}", ColumnTransformer([("num", ${s.method === 'standard' ? 'StandardScaler()' : 'MinMaxScaler()'}, ${num})], remainder="passthrough", verbose_feature_names_out=False))`;
    return `("${name}", SelectKBest(f_classif, k=min(${s.k}, X.shape[1])))`;
  });
  const model = p.model.kind === 'logistic' ? 'LogisticRegression(max_iter=1000)' : p.model.kind === 'knn' ? `KNeighborsClassifier(n_neighbors=${p.model.k})` : `DecisionTreeClassifier(max_depth=${p.model.depth}, random_state=0)`;
  steps.push(`("model", ${model})`);

  const cells: Cell[] = [
    md(`# ${text.title}\n\n${text.intro}`),
    code(`import io
import pandas as pd
from sklearn import set_config
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

set_config(transform_output="pandas")`),
    md(`## ${text.data}`),
    code(`CSV = """${csv}"""
df = pd.read_csv(io.StringIO(CSV))
X, y = df.drop(columns=["${ds.target}"]), df["${ds.target}"]
${prep.join('\n')}
y = y.loc[X.index]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
df.head()`.replace('\n\ny = y.loc', '\ny = y.loc')),
    md(`## ${text.pipeline}`),
    code(`pipe = Pipeline([\n${steps.map((s) => `    ${s},`).join('\n')}\n])\npipe`),
    md(`## ${text.evaluate}`),
    code(`pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)
print("test accuracy:", round(accuracy_score(y_test, pred), 3))
print("F1:", round(f1_score(y_test, pred), 3))`),
  ];
  return notebookShell(cells);
}
