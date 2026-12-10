'use client';
import { useEffect } from 'react';

const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? '';

/** Registers the offline service worker (FR-S-06) in production builds; dev servers would serve stale code. */
export function PwaRegister() {
  useEffect(() => {
    if (process.env.NODE_ENV !== 'production' || !('serviceWorker' in navigator)) return;
    navigator.serviceWorker.register(`${basePath}/sw.js`, { scope: `${basePath}/` }).catch(() => {
      // Offline support is optional; the site works the same without it.
    });
  }, []);
  return null;
}
