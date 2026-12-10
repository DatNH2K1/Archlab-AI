'use client';
import Link from 'next/link';
import { useLocale, useTranslations } from 'next-intl';
import { useMemo, useState } from 'react';
import { createRng, shuffle } from '@/core/random';
import { glossary } from '@/content/glossary';
import { type Question, pickQuestions, questions, quizChapters } from '@/content/quiz';
import { BOX_DAYS, boxCounts, dueCards } from '@/content/srs';
import type { ChapterId } from '@/labs/chapters';
import { labPath, labs } from '@/labs/registry';
import { recordAnswer, recordCard, useProgressReady, useReview } from '../learn/progress';

const btn = 'rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-40';
const ghost = 'rounded-lg border border-line bg-surface px-4 py-2 text-sm font-medium text-ink transition hover:bg-canvas disabled:opacity-40';
const EXAM_SIZE = 20;

type Tab = 'quiz' | 'cards';

/** Review section (FR-R-02, FR-R-03): scenario quiz in practice or exam mode, and glossary flashcards. */
export function ReviewHub() {
  const t = useTranslations('Review');
  const [tab, setTab] = useState<Tab>('quiz');
  return (
    <div className="mx-auto flex max-w-3xl flex-col gap-6">
      <div className="flex flex-col gap-2">
        <h1 className="text-3xl font-semibold tracking-tight">{t('title')}</h1>
        <p className="text-muted">{t('intro', { questions: questions.length, cards: glossary.length })}</p>
      </div>
      <div role="tablist" className="flex gap-1 self-start rounded-lg border border-line bg-surface p-1 text-sm">
        {(['quiz', 'cards'] as const).map((k) => (
          <button key={k} type="button" role="tab" aria-selected={tab === k} onClick={() => setTab(k)}
            className={`rounded-md px-4 py-1.5 transition ${tab === k ? 'bg-accent-soft font-medium text-accent' : 'text-muted hover:text-ink'}`}>
            {t(`tabs.${k}`)}
          </button>
        ))}
      </div>
      {tab === 'quiz' ? <Quiz /> : <Flashcards />}
    </div>
  );
}

// ---------------------------------------------------------------- quiz

type Session = { mode: 'practice' | 'exam'; list: Question[]; i: number; picks: (number | null)[] };

function Quiz() {
  const t = useTranslations('Review');
  const tc = useTranslations('Home.chapters');
  const review = useReview();
  const [chapter, setChapter] = useState<ChapterId | 'all'>('all');
  const [onlyMissed, setOnlyMissed] = useState(false);
  const [session, setSession] = useState<Session | null>(null);

  const pool = useMemo(() => questions.filter((q) => (chapter === 'all' || q.chapter === chapter) && (!onlyMissed || review.quiz[q.id] === false)), [chapter, onlyMissed, review.quiz]);
  const answered = questions.filter((q) => q.id in review.quiz).length;
  const right = questions.filter((q) => review.quiz[q.id]).length;

  const start = (mode: Session['mode']) => {
    const list = pickQuestions(pool, mode === 'exam' ? EXAM_SIZE : pool.length, Date.now() % 1e9);
    setSession({ mode, list, i: 0, picks: list.map(() => null) });
  };

  if (session) return <QuizSession session={session} setSession={setSession} />;

  return (
    <section className="flex flex-col gap-4 rounded-xl border border-line bg-surface p-5">
      <p className="text-sm text-muted">{t('quizStats', { answered, total: questions.length, right })}</p>
      <label className="flex flex-col gap-1 text-sm">
        <span className="font-medium">{t('chapter')}</span>
        <select value={chapter} onChange={(e) => setChapter(e.target.value as ChapterId | 'all')} className="rounded-lg border border-line bg-canvas px-3 py-2">
          <option value="all">{t('allChapters')}</option>
          {quizChapters.map((c) => <option key={c} value={c}>{tc(c)}</option>)}
        </select>
      </label>
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={onlyMissed} onChange={(e) => setOnlyMissed(e.target.checked)} />
        {t('onlyMissed')}
      </label>
      <p className="text-xs text-muted">{t('poolSize', { n: pool.length })}</p>
      <div className="flex flex-wrap gap-2">
        <button type="button" className={btn} disabled={!pool.length} onClick={() => start('practice')}>{t('practice')}</button>
        <button type="button" className={ghost} disabled={!pool.length} onClick={() => start('exam')}>{t('exam', { n: Math.min(EXAM_SIZE, pool.length) })}</button>
      </div>
      <p className="text-xs leading-relaxed text-muted">{t('modesHint')}</p>
    </section>
  );
}

function QuizSession({ session, setSession }: { session: Session; setSession: (s: Session | null) => void }) {
  const t = useTranslations('Review');
  const tl = useTranslations('Labs');
  const locale = useLocale() as 'vi' | 'en';
  const { mode, list, i, picks } = session;
  const finished = i >= list.length;

  if (finished) {
    const score = list.filter((q, k) => picks[k] === q.answer).length;
    return (
      <section className="flex flex-col gap-4 rounded-xl border border-line bg-surface p-5">
        <h2 className="text-xl font-semibold">{t('score', { score, total: list.length })}</h2>
        {mode === 'exam' && <ol className="flex flex-col gap-3">
          {list.map((q, k) => <li key={q.id}><Answered q={q} pick={picks[k] ?? null} /></li>)}
        </ol>}
        <button type="button" className={`${btn} self-start`} onClick={() => setSession(null)}>{t('done')}</button>
      </section>
    );
  }

  const q = list[i]!;
  const pick = picks[i] ?? null;
  const text = q[locale];
  const lab = labs.find((l) => l.id === q.lab);
  const choose = (k: number) => {
    if (pick !== null && mode === 'practice') return;
    recordAnswer(q.id, k === q.answer);
    const next = picks.slice();
    next[i] = k;
    setSession(mode === 'exam' ? { ...session, picks: next, i: i + 1 } : { ...session, picks: next });
  };

  return (
    <section className="flex flex-col gap-4 rounded-xl border border-line bg-surface p-5">
      <div className="flex items-center justify-between text-xs text-muted">
        <span>{t('questionOf', { n: i + 1, total: list.length })}</span>
        <button type="button" className="hover:text-ink" onClick={() => setSession({ ...session, i: list.length })}>{t('finish')}</button>
      </div>
      <p className="leading-relaxed font-medium">{text.q}</p>
      <div className="flex flex-col gap-2">
        {text.options.map((o, k) => {
          const shown = mode === 'practice' && pick !== null;
          const tone = !shown ? 'border-line hover:border-accent/60' : k === q.answer ? 'border-train bg-train/10' : k === pick ? 'border-test bg-test/10' : 'border-line opacity-60';
          return (
            <button key={k} type="button" onClick={() => choose(k)} className={`rounded-lg border px-4 py-2.5 text-left text-sm transition ${tone}`}>
              <span className="mr-2 font-mono text-muted">{'ABCD'[k]}</span>{o}
            </button>
          );
        })}
      </div>
      {mode === 'practice' && pick !== null && <>
        <p className={`rounded-lg px-3 py-2 text-sm ${pick === q.answer ? 'bg-train/10 text-train' : 'bg-test/10 text-test'}`}>{pick === q.answer ? t('correct') : t('wrong')}</p>
        <p className="text-sm leading-relaxed text-ink/85">{text.explain}</p>
        <div className="flex flex-wrap items-center gap-3">
          <button type="button" className={btn} onClick={() => setSession({ ...session, i: i + 1 })}>{i + 1 < list.length ? t('next') : t('seeScore')}</button>
          {lab && <Link href={`/${locale}${labPath(lab)}`} className="text-sm text-accent hover:underline">{t('openLab', { name: tl(`${lab.id.replace('.', '_')}.title`) })}</Link>}
        </div>
      </>}
    </section>
  );
}

/** One exam question with the learner's pick and the explanation, for the end-of-exam review. */
function Answered({ q, pick }: { q: Question; pick: number | null }) {
  const t = useTranslations('Review');
  const locale = useLocale() as 'vi' | 'en';
  const text = q[locale];
  const ok = pick === q.answer;
  return (
    <div className={`flex flex-col gap-1 rounded-lg border p-3 text-sm ${ok ? 'border-train/50' : 'border-test/50'}`}>
      <p className="font-medium">{text.q}</p>
      {!ok && <p className="text-test">{t('yourAnswer')}: {pick === null ? t('skipped') : text.options[pick]}</p>}
      <p className="text-train">{t('rightAnswer')}: {text.options[q.answer]}</p>
      <p className="text-ink/80">{text.explain}</p>
    </div>
  );
}

// ---------------------------------------------------------------- flashcards

function Flashcards() {
  const t = useTranslations('Review');
  const tg = useTranslations('Glossary');
  const ready = useProgressReady();
  const { deck } = useReview();
  // The queue is fixed when a round starts, so answering a card does not reshuffle the rest.
  const [queue, setQueue] = useState<string[] | null>(null);
  const [flipped, setFlipped] = useState(false);
  const keys = useMemo(() => glossary.map((g) => g.key), []);
  const now = Date.now();
  const due = ready ? dueCards(keys, deck, now) : [];
  const counts = boxCounts(deck);

  if (queue && queue.length) {
    const key = queue[0]!;
    const answer = (knew: boolean) => {
      recordCard(key, knew);
      setFlipped(false);
      // A forgotten card goes to the back of this round's queue.
      setQueue(knew ? queue.slice(1) : [...queue.slice(1), key]);
    };
    return (
      <section className="flex flex-col gap-4">
        <p className="text-xs text-muted">{t('cardsLeft', { n: queue.length })}</p>
        <button type="button" onClick={() => setFlipped((f) => !f)} aria-label={t('flip')}
          className="flex min-h-56 flex-col items-center justify-center gap-3 rounded-xl border border-line bg-surface p-6 text-center transition hover:border-accent/50">
          <span className="text-2xl font-semibold">{tg(`terms.${key}.name`)}</span>
          {flipped ? <>
            {tg(`terms.${key}.en`) !== tg(`terms.${key}.name`) && <span className="text-sm text-muted italic">{tg(`terms.${key}.en`)}</span>}
            <span className="max-w-lg leading-relaxed text-ink/85">{tg(`terms.${key}.def`)}</span>
          </> : <span className="text-xs text-muted">{t('flipHint')}</span>}
        </button>
        <div className="flex justify-center gap-3">
          <button type="button" className={ghost} disabled={!flipped} onClick={() => answer(false)}>{t('again')}</button>
          <button type="button" className={btn} disabled={!flipped} onClick={() => answer(true)}>{t('knew')}</button>
        </div>
      </section>
    );
  }

  return (
    <section className="flex flex-col gap-4 rounded-xl border border-line bg-surface p-5">
      <p className="text-sm">{queue ? t('roundDone') : t('dueNow', { n: due.length })}</p>
      <div className="grid grid-cols-6 gap-2 text-center">
        {BOX_DAYS.map((d, b) => (
          <div key={b} className="rounded-lg bg-canvas px-2 py-2">
            <div className="font-mono text-lg">{counts[b]}</div>
            <div className="text-[10px] text-muted">{b === 0 ? t('boxNew') : t('boxDays', { d })}</div>
          </div>
        ))}
      </div>
      <p className="text-xs leading-relaxed text-muted">{t('cardsHint', { total: keys.length })}</p>
      <div className="flex flex-wrap gap-2">
        <button type="button" className={btn} disabled={!due.length} onClick={() => { setFlipped(false); setQueue(due); }}>{t('startCards')}</button>
        <button type="button" className={ghost} onClick={() => { setFlipped(false); setQueue(shuffle(keys.slice(), createRng(Date.now() % 1e9))); }}>{t('allCards')}</button>
      </div>
    </section>
  );
}
