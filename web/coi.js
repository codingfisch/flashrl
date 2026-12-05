// Service worker that adds the COOP/COEP headers GitHub Pages can't send: cross-origin isolated pages can share memory
// with threads, which env.js's training uses. A page registers it, then reloads once to be served through it.
function isolate(response) {
    if (response.status === 0) return response;  // opaque: its headers can't be set
    const headers = new Headers(response.headers);
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
    return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
    if (e.request.cache === 'only-if-cached' && e.request.mode !== 'same-origin') return;  // throws in fetch
    e.respondWith(fetch(e.request).then(isolate));
});
