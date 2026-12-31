// Guarda la app en el móvil para que funcione sin conexión. Al cambiar archivos, cambia V.
const V='encuadres-163cc63e',FILES=["./", "motor.js", "guia.js", "manifest.webmanifest", "icono-192.png", "ia/cls.tflite", "ia/det.tflite", "ia/face.tflite", "ia/nima.tflite", "ia/zonas.tflite", "ia/vision_bundle.mjs", "ia/vision_wasm_internal.js", "ia/vision_wasm_internal.wasm", "letra/400.woff2", "letra/500.woff2", "letra/600.woff2"];
self.addEventListener('install',e=>e.waitUntil(caches.open(V).then(c=>c.addAll(FILES)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x.startsWith('encuadres-')&&x!==V).map(x=>caches.delete(x)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{if(e.request.method==='GET'&&new URL(e.request.url).origin===location.origin)e.respondWith(caches.open(V).then(c=>c.match(e.request,{ignoreSearch:true})).then(r=>r||fetch(e.request)))});
