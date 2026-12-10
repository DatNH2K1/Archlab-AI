import type { CodeExercise } from './schema';

/** Localized text placed around the code cells. */
export type NotebookText = {
  title: string;
  intro: string;
  task: string;
  /** Heading of the learner's cell. */
  yourCode: string;
  /** Heading of the test cell. */
  tests: string;
  hintsTitle: string;
  hints: string[];
  solutionTitle: string;
};

export type Cell =
  | { cell_type: 'markdown'; metadata: Record<string, never>; source: string[] }
  | { cell_type: 'code'; metadata: Record<string, never>; execution_count: null; outputs: []; source: string[] };

/** nbformat stores sources as lines that keep their trailing newline. */
const lines = (s: string) => s.replace(/\n+$/, '').split('\n').map((l, i, all) => (i < all.length - 1 ? `${l}\n` : l));
export const md = (s: string): Cell => ({ cell_type: 'markdown', metadata: {}, source: lines(s) });
export const code = (s: string): Cell => ({ cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: lines(s) });

/** Python that runs every check of the exercise against the functions defined above and prints one line per test. */
export function testCell(ex: Pick<CodeExercise, 'tests' | 'hiddenTests'>) {
  const tests = [...ex.tests, ...ex.hiddenTests].map((t) => ({ name: t.name, code: t.code }));
  return `import json, numpy as np

def close(a, b, tol=1e-6):
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol, rtol=tol))

_tests = json.loads(${JSON.stringify(JSON.stringify(tests))})
_passed = 0
for _t in _tests:
    try:
        exec(_t["code"], {**globals(), "close": close})
        _passed += 1
        print("✓", _t["name"])
    except Exception as e:
        print("✗", _t["name"], "-", str(e) or type(e).__name__)
print(f"{_passed}/{len(_tests)}")
`;
}

/** An nbformat 4 notebook with the given cells and a Python 3 kernel. */
export const notebookShell = (cells: Cell[]) => ({
  nbformat: 4,
  nbformat_minor: 5,
  metadata: {
    kernelspec: { name: 'python3', display_name: 'Python 3', language: 'python' },
    language_info: { name: 'python' },
  },
  cells,
});

/** Saves a notebook as a .ipynb download (browser only). */
export function downloadNotebook(nb: object, fileName: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(nb, null, 1)], { type: 'application/x-ipynb+json' }));
  Object.assign(document.createElement('a'), { href: url, download: fileName }).click();
  URL.revokeObjectURL(url);
}

/** A lab's exercise as a Jupyter notebook (nbformat 4) the learner runs in Jupyter or Colab. */
export function buildNotebook(ex: CodeExercise, text: NotebookText) {
  const hints = text.hints.map((h, i) => `<details><summary>${text.hintsTitle} ${i + 1}</summary>\n\n${h}\n\n</details>`).join('\n\n');
  return notebookShell([
    md(`# ${text.title}\n\n${text.intro}\n\n${text.task}`),
    md(`## ${text.yourCode}`),
    code(ex.starter),
    md(`## ${text.tests}`),
    code(testCell(ex)),
    md(hints),
    md(`<details><summary>${text.solutionTitle}</summary>\n\n\`\`\`python\n${ex.solution.replace(/\n+$/, '')}\n\`\`\`\n\n</details>`),
  ]);
}

/** File name for a lab id like "ch01.linear-regression". */
export const notebookFileName = (labId: string) => `archlab-${labId.replace('.', '-')}.ipynb`;
