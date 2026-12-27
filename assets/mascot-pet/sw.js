// Keeps the mascot on the phone: it opens at once and offline, and refreshes its files in the background.
const CACHE = "qw-pet-v4";
const OUTFITS = ["suit", "pajama"].flatMap((o) => ["winter", "spring", "summer", "autumn"].map((s) => `sprites-${o}-${s}.png`));
const FILES = ["./", "sprites.png", ...OUTFITS, "manifest.webmanifest", "icon-180.png", "icon-192.png"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys()
    .then((keys) => Promise.all(keys.filter((k) => k.startsWith("qw-pet-") && k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET" || !e.request.url.startsWith(self.registration.scope)) return;
  const fresh = caches.open(CACHE).then((c) => fetch(e.request).then((r) => {
    if (r.ok) c.put(e.request, r.clone());
    return r;
  }));
  e.waitUntil(fresh.catch(() => undefined));
  e.respondWith(caches.match(e.request, { ignoreSearch: true }).then((hit) => hit || fresh));
});
