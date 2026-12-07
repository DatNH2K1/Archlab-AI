'use client';
import { useTranslations } from 'next-intl';
import { useState } from 'react';
import type { FinalMetrics } from '@/engine/train';
import { passes, scoreStars } from '@/labs/evaluate';
import type { Nn2dLab } from '@/labs/schema';
import { NNPlayground } from '../playground/NNPlayground';
import { InfoTip } from '../ui/InfoTip';
import { useHelp } from '../ui/useHelp';
import { LabShell, type Neighbor, StarTier, useBestStars } from './LabShell';

const metricHelpKey = { test_accuracy: 'testAcc', test_loss: 'testLoss', train_loss: 'trainLoss', params: 'params', epochs: 'epochsUsed' } as const;

/** Training lab: challenge checklist scored on the final metrics of a playground run. */
export function LabView({ lab, prev, next }: { lab: Nn2dLab; prev: Neighbor; next: Neighbor }) {
  const tc = useTranslations('Lab');
  const [result, setResult] = useState<FinalMetrics | null>(null);
  const { best, record } = useBestStars(lab.id);
  const { help, infoLabel } = useHelp();

  const onFinish = (m: FinalMetrics) => {
    setResult(m);
    record(scoreStars(lab, m));
  };

  const stars = result ? scoreStars(lab, result) : 0;

  const side = (
    <>
      <ol className="flex flex-col gap-2">
        {lab.stars.map((tier, i) => (
          <StarTier key={i} tier={i + 1} ok={result ? tier.every((c) => passes(c, result)) && stars > i : null}>
            {tier.map((c) => (
              <span key={c.metric} className="flex flex-wrap items-center gap-1">
                {tc(`metric.${c.metric}`)}
                <InfoTip help={help('metrics', metricHelpKey[c.metric])} label={infoLabel(tc(`metric.${c.metric}`))} />
                <span className="font-mono">{c.op === '>=' ? '≥' : '≤'} {c.value}</span>
                {result && <span className={`ml-2 font-mono text-xs ${passes(c, result) ? 'text-train' : 'text-test'}`}>({Number(result[c.metric].toFixed(3))})</span>}
              </span>
            ))}
          </StarTier>
        ))}
      </ol>
      {result && (
        <p className={`rounded-lg px-3 py-2 text-sm font-medium ${stars ? 'bg-train/10 text-train' : 'bg-test/10 text-test'}`}>
          {stars ? tc('result', { stars, total: lab.stars.length }) : tc('tryAgain')}
        </p>
      )}
    </>
  );

  return (
    <LabShell lab={lab} totalStars={lab.stars.length} best={best} side={side} prev={prev} next={next}>
      <NNPlayground initialConfig={lab.initialConfig} seed={lab.seed} locked={lab.locked} onFinish={onFinish} />
    </LabShell>
  );
}
