/*
 * Service worker for offline use (FR-S-06). Pages and data are cached as they are visited, so a lab opened once
 * keeps working without a network:
 * - hashed build files (_next/static) and model/dataset files from known CDNs: cache first, they never change;
 * - pages and everything else on this site: network first, falling back to the cached copy when offline.
 */
const VERSION = 'v1';
const STATIC = `archlab-static-${VERSION}`;
const PAGES = `archlab-pages-${VERSION}`;
const SCOPE = new URL(self.registration.scope);
const CDN_HOSTS = ['storage.googleapis.com', 'cdn.jsdelivr.net'];

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(PAGES).then((c) => c.addAll([new URL('vi/', SCOPE).href, new URL('en/', SCOPE).href])).catch(() => {}));
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith('archlab-') && k !== STATIC && k !== PAGES).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

const cacheFirst = async (request) => {
  const hit = await caches.match(request);
  if (hit) return hit;
  const res = await fetch(request);
  if (res.ok) (await caches.open(STATIC)).put(request, res.clone());
  return res;
};

const networkFirst = async (request) => {
  try {
    const res = await fetch(request);
    if (res.ok) (await caches.open(PAGES)).put(request, res.clone());
    return res;
  } catch (err) {
    const hit = await caches.match(request, { ignoreVary: true });
    if (hit) return hit;
    // An uncached page offline: show the home page of the same locale, which links to what is cached.
    if (request.mode === 'navigate') {
      const locale = new URL(request.url).pathname.slice(SCOPE.pathname.length).startsWith('en') ? 'en/' : 'vi/';
      const home = await caches.match(new URL(locale, SCOPE).href);
      if (home) return home;
    }
    throw err;
  }
};

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  if (url.origin === SCOPE.origin) {
    if (!url.pathname.startsWith(SCOPE.pathname)) return;
    event.respondWith(url.pathname.includes('/_next/static/') ? cacheFirst(request) : networkFirst(request));
  } else if (CDN_HOSTS.includes(url.hostname)) {
    event.respondWith(cacheFirst(request));
  }
});
