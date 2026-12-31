// Guarda la app en el móvil para que funcione sin conexión. Al cambiar archivos, cambia V.
// GRANDES no se vuelve a descargar en cada versión: si cambia un modelo, dale otro nombre de archivo.
const V='encuadres-f276fba6',G='modelos-1',FILES=["./", "motor.js", "rastreo.js", "guia.js", "manifest.webmanifest", "icono-192.png"],
 GRANDES=["ia/cls.tflite", "ia/det.tflite", "ia/face.tflite", "ia/nima.tflite", "ia/zonas.tflite", "ia/vision_bundle.mjs", "ia/vision_wasm_internal.js", "ia/vision_wasm_internal.wasm", "letra/400.woff2", "letra/500.woff2", "letra/600.woff2"];
const put=async(c,f)=>{const r=await fetch(new Request(f,{cache:'reload'}));if(!r.ok)throw Error(f);await c.put(f,r)};
self.addEventListener('install',e=>e.waitUntil((async()=>{const g=await caches.open(G),c=await caches.open(V);
 await Promise.all(GRANDES.map(async f=>{if(await g.match(f))return;const r=await caches.match(f);r?await g.put(f,r):await put(g,f)}));await Promise.all(FILES.map(f=>put(c,f)));await self.skipWaiting()})()));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x.startsWith('encuadres-')&&x!==V).map(x=>caches.delete(x)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{if(e.request.method==='GET'&&new URL(e.request.url).origin===location.origin)e.respondWith((async()=>{for(const n of[V,G]){const r=await(await caches.open(n)).match(e.request,{ignoreSearch:true});if(r)return r}return fetch(e.request)})())});
