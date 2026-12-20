// Offline-shell Service Worker for Unified Entropy Codec Studio PWA
const CACHE_NAME = 'ecdc-studio-v2';
const SHELL_ASSETS = [
  './',
  './index.html',
  './themes.css',
  './theme-manifest.js',
  './styles.css',
  './app.js',
  './active-codec-store.js',
  './backend.js',
  './wasm-bridge.js',
  './logger.js',
  './ecdc.wasm',
  './tree/wiki-tree-store.js',
  './tree/tree-viz.js',
  './tree/embeddings-view.js',
  './bench/bench-controller.js',
  './wiki/wiki.css',
  './wiki/tar-reader.js',
  './wiki/sfx-decoder.js',
  './wiki/wikitext.js',
  './wiki/codec-library.js',
  './wiki/article-surprisal.js',
  './wiki/article-pareto.js',
  './wiki/article-histogram.js',
  './wiki/custom-codec.js',
  './manifest.webmanifest',
  './favicon.svg',
  './favicon-32.png',
  './icon-192.png',
  './icon-512.png',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(SHELL_ASSETS))
      .catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k.startsWith('ecdc-studio-') && k !== CACHE_NAME)
            .map((k) => caches.delete(k))
        )
      )
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  if (event.request.headers.has('range')) return;
  const url = new URL(event.request.url);
  if (url.pathname.startsWith('/api/')) return;

  event.respondWith(fetch(event.request).catch(() => caches.match(event.request)));
});
