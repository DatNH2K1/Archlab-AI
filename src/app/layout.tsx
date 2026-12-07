import type { ReactNode } from 'react';
import './globals.css';

/** Root layout only passes children; <html> lives in app/[locale]/layout.tsx so `lang` is set per locale. */
export default function RootLayout({ children }: { children: ReactNode }) {
  return children;
}
