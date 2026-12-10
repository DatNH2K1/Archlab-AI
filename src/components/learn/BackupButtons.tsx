'use client';
import { useTranslations } from 'next-intl';
import { useRef, useState } from 'react';
import { parseBackup, toBackupFile } from './backup';
import { exportData, importData } from './progress';

const btn = 'rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:bg-canvas';

/** Download all progress as a JSON file, or merge one back in (FR-S-02). */
export function BackupButtons() {
  const t = useTranslations('Backup');
  const input = useRef<HTMLInputElement>(null);
  const [status, setStatus] = useState<{ ok: boolean; text: string } | null>(null);

  const download = async () => {
    const file = toBackupFile(await exportData());
    const url = URL.createObjectURL(new Blob([JSON.stringify(file)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `archlab-ai-backup-${file.exportedAt.slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const upload = async (f: File | undefined) => {
    if (!f) return;
    try {
      const data = parseBackup(await f.text());
      await importData(data);
      setStatus({ ok: true, text: t('imported', { labs: Object.keys(data.progress).length, runs: data.runs.length }) });
    } catch {
      setStatus({ ok: false, text: t('invalid') });
    }
    if (input.current) input.current.value = '';
  };

  return (
    <div className="flex flex-wrap items-center gap-2">
      <button type="button" className={btn} onClick={download}>{t('export')}</button>
      <button type="button" className={btn} onClick={() => input.current?.click()}>{t('import')}</button>
      <input ref={input} type="file" accept="application/json,.json" className="hidden" onChange={(e) => upload(e.target.files?.[0])} />
      {status && <span className={`text-xs ${status.ok ? 'text-train' : 'text-test'}`}>{status.text}</span>}
    </div>
  );
}
