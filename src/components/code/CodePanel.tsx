'use client';
import { useTranslations } from 'next-intl';
import { useCallback, useEffect, useRef, useState } from 'react';
import { PythonRunner } from '@/engine/python/runner';
import { buildProgram, type CodeExercise, type CodeTestResult, SOLUTION_AFTER_FAILS } from '@/labs/code/schema';
import { Card } from '../ui/Card';
import { loadConfig, recordCoded, saveConfig, useProgress } from '../learn/progress';
import { CodeEditor } from './CodeEditor';

/** Shared across labs so Pyodide downloads once per page session. */
let runner: PythonRunner | null = null;
const getRunner = () => (runner ??= new PythonRunner());

/** Run time limit (FR-C-08); a runaway loop terminates the worker. */
const RUN_TIMEOUT_MS = 10_000;

type Status = 'idle' | 'loading' | 'running';
/** Drafts are stored next to playground configs under their own key. */
const draftKey = (labId: string) => `code:${labId}`;

/** Code mode of a lab: Python editor, graded tests, hints and the reference solution (FR-C-01..08). */
export function CodePanel({ labId, exercise }: { labId: string; exercise: CodeExercise }) {
  const t = useTranslations('Code');
  const tl = useTranslations(`Labs.${labId.replace('.', '_')}.code`);
  const coded = useProgress()[labId]?.coded ?? false;
  const [code, setCode] = useState(() => loadConfig<string>(draftKey(labId)) ?? exercise.starter);
  const [status, setStatus] = useState<Status>('idle');
  const [results, setResults] = useState<CodeTestResult[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [stdout, setStdout] = useState('');
  const [fails, setFails] = useState(0);
  const [hintsShown, setHintsShown] = useState(0);
  const [showSolution, setShowSolution] = useState(false);
  const busy = useRef(false);

  useEffect(() => saveConfig(draftKey(labId), code), [labId, code]);

  const run = useCallback(async () => {
    if (busy.current) return;
    busy.current = true;
    setError(null);
    try {
      const r = getRunner();
      setStatus('loading');
      const loaded = await r.load(exercise.packages);
      if (!loaded.ok) throw new Error(loaded.error ?? 'load failed');
      setStatus('running');
      const out = await r.run(`${buildProgram(exercise, code)}\n__result`, RUN_TIMEOUT_MS);
      setStdout(out.stdout);
      if (!out.ok) throw new Error(out.error === 'timeout' ? t('timeout', { s: RUN_TIMEOUT_MS / 1000 }) : out.error);
      const res = JSON.parse(String(out.result)) as CodeTestResult[];
      setResults(res);
      if (res.every((x) => x.ok)) recordCoded(labId);
      else setFails((n) => n + 1);
    } catch (e) {
      setResults(null);
      setError(e instanceof Error ? e.message : String(e));
      setFails((n) => n + 1);
    } finally {
      busy.current = false;
      setStatus('idle');
    }
  }, [code, exercise, labId, t]);

  const passed = results?.filter((r) => r.ok).length ?? 0;
  const allOk = results !== null && passed === results.length;
  const solutionOpen = fails >= SOLUTION_AFTER_FAILS || coded;
  const visibleCode = (name: string) => exercise.tests.find((x) => x.name === name)?.code;

  return (
    <div className="grid h-full gap-4 lg:grid-cols-[minmax(0,1fr)_380px]">
      <div className="flex min-h-[420px] flex-col gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" onClick={run} disabled={status !== 'idle'}
            className="rounded-lg bg-accent px-4 py-2 text-sm font-semibold text-white transition hover:opacity-90 disabled:opacity-50">
            {status === 'loading' ? t('loading') : status === 'running' ? t('running') : t('run')}
          </button>
          <span className="text-xs text-muted">{t('shortcut')}</span>
          <div className="flex-1" />
          {coded && <span className="rounded-full bg-train/10 px-2.5 py-1 text-xs font-medium text-train">{t('badge')}</span>}
          <button type="button" onClick={() => window.confirm(t('resetConfirm')) && setCode(exercise.starter)}
            className="rounded-lg border border-line px-3 py-1.5 text-sm text-muted hover:border-accent/50 hover:text-ink">{t('resetCode')}</button>
        </div>
        <div className="min-h-0 flex-1"><CodeEditor value={code} onChange={setCode} onRun={run} /></div>
        {stdout && (
          <pre className="max-h-40 overflow-auto rounded-xl border border-line bg-surface p-3 font-mono text-xs whitespace-pre-wrap">{stdout}</pre>
        )}
      </div>

      <div className="flex flex-col gap-4">
        <Card title={t('task')}>
          <p className="text-sm leading-relaxed">{tl('task')}</p>
        </Card>

        <Card title={t('tests')} aside={results && <span className={`font-mono text-xs ${allOk ? 'text-train' : 'text-test'}`}>{t('passed', { n: passed, total: results.length })}</span>}>
          {error && <p className="mb-3 rounded-lg bg-test/10 px-3 py-2 font-mono text-xs whitespace-pre-wrap text-test">{error}</p>}
          {allOk && <p className="mb-3 rounded-lg bg-train/10 px-3 py-2 text-sm font-medium text-train">{t('allPassed')}</p>}
          <ul className="flex flex-col gap-2">
            {[...exercise.tests.map((x) => ({ name: x.name, hidden: false })), ...exercise.hiddenTests.map((x) => ({ name: x.name, hidden: true }))].map((test, i) => {
              const r = results?.find((x) => x.name === test.name);
              return (
                <li key={test.name} className={`rounded-lg border px-2.5 py-2 text-xs ${r ? (r.ok ? 'border-train/40 bg-train/5' : 'border-test/30 bg-test/5') : 'border-line'}`}>
                  <div className="flex items-center gap-2">
                    <span className={r ? (r.ok ? 'text-train' : 'text-test') : 'text-muted'}>{r ? (r.ok ? '✓' : '✗') : '○'}</span>
                    <span className="font-medium">{test.hidden ? t('hiddenTest', { n: i + 1 - exercise.tests.length }) : test.name}</span>
                  </div>
                  {!test.hidden && (
                    <details className="mt-1">
                      <summary className="cursor-pointer text-muted">{t('showTest')}</summary>
                      <pre className="mt-1 overflow-auto font-mono text-[11px] whitespace-pre-wrap text-muted">{visibleCode(test.name)}</pre>
                    </details>
                  )}
                  {r && !r.ok && r.message && <p className="mt-1 font-mono text-[11px] whitespace-pre-wrap text-test">{r.message}</p>}
                </li>
              );
            })}
          </ul>
        </Card>

        <Card title={t('help')}>
          <div className="flex flex-col gap-2 text-sm">
            {Array.from({ length: hintsShown }, (_, i) => (
              <p key={i} className="rounded-lg bg-accent-soft px-3 py-2 leading-relaxed">{tl(`hint${i + 1}`)}</p>
            ))}
            {hintsShown < exercise.hints && (
              <button type="button" onClick={() => setHintsShown((n) => n + 1)} className="self-start rounded-lg border border-line px-3 py-1.5 hover:border-accent/50">
                {t('showHint', { n: hintsShown + 1, total: exercise.hints })}
              </button>
            )}
            {solutionOpen ? (
              <>
                <button type="button" onClick={() => setShowSolution((s) => !s)} className="self-start rounded-lg border border-line px-3 py-1.5 hover:border-accent/50">
                  {showSolution ? t('hideSolution') : t('showSolution')}
                </button>
                {showSolution && <pre className="overflow-auto rounded-lg border border-line bg-canvas p-3 font-mono text-xs">{exercise.solution}</pre>}
              </>
            ) : (
              <p className="text-xs text-muted">{t('solutionLocked', { n: SOLUTION_AFTER_FAILS - fails })}</p>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}
