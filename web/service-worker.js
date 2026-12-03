const CACHE = 'safewalk-shell-v9';
self.addEventListener('install', event => {
  event.waitUntil(caches.open(CACHE).then(cache => cache.addAll(['/','/travel-places.js','/location-picker.js','/nearby-places.js','/nearby_app.js','/companion_app.js','/offline_reports.js','/report_app.js','/health_support.js','/admin_controls.js','/map_repair.js','/wellness_calendar.js','/my_reports_app.js','/community_feedback.js','/kindness_app.js'])));
  self.skipWaiting();
});
self.addEventListener('activate', event => {
  event.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(key => key !== CACHE).map(key => caches.delete(key)))));
  self.clients.claim();
});
self.addEventListener('fetch', event => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== 'GET' || url.origin !== self.location.origin || url.pathname.startsWith('/api/')) return;
  if (url.pathname === '/') {
    event.respondWith(fetch(request).then(response => {
      if (response.ok) caches.open(CACHE).then(cache => cache.put('/', response.clone()));
      return response;
    }).catch(() => caches.match('/')));
  } else if (['/travel-places.js','/location-picker.js','/nearby-places.js','/nearby_app.js','/companion_app.js','/report_app.js','/offline_reports.js','/health_support.js','/admin_controls.js','/map_repair.js','/wellness_calendar.js','/my_reports_app.js','/community_feedback.js','/kindness_app.js'].includes(url.pathname)) {
    event.respondWith(fetch(request).then(response => {
      if (response.ok) caches.open(CACHE).then(cache => cache.put(request, response.clone()));
      return response;
    }).catch(() => caches.match(request)));
  }
});
