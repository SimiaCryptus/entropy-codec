// Minimal offline-shell Service Worker for ecdc Wiki Reader PWA
const CACHE_NAME = 'ecdc-wiki-v4';
const SHELL_ASSETS = [
  './',
  './index.html',
  './wiki.css',
  './wiki.js',
  './tar-reader.js',
  './sfx-decoder.js',
  './wikitext.js',
  './codec-library.js',
  './article-pareto.js',
  './article-histogram.js',
  './custom-codec.js',
  './manifest.webmanifest',
  '../wasm-bridge.js',
  '../ecdc.wasm',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_ASSETS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  // Let browser handle HTTP Range requests directly (e.g. remote .ecdc.tar streaming)
  if (event.request.headers.has('range')) return;
  event.respondWith(
    fetch(event.request).catch(() => caches.match(event.request))
  );
});
