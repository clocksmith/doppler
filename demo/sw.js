// The demo's offline worker, retired. Doppler has one page now (owner,
// 2026-12-13), at /observatory/, with its own worker. A browser that installed
// the demo as an app still checks this address for updates; this version
// deletes the demo's kept copy of its files and unregisters itself, so the
// old address reaches the network (and its redirect) again.
const RETIRED_CACHE_PREFIXES = ['doppler-demo-shell-', 'doppler-world-shell-'];

self.addEventListener('install', () => { self.skipWaiting(); });

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (RETIRED_CACHE_PREFIXES.some((prefix) => key.startsWith(prefix))) await caches.delete(key);
    }
    await self.registration.unregister();
    for (const client of await self.clients.matchAll({ type: 'window' })) client.navigate(client.url);
  })());
});
