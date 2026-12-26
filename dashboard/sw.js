const CACHE='skanda-shell-v2';
const SHELL=['./','./index.html','./styles.css','./app.js','./manifest.webmanifest','./icon.svg'];
self.addEventListener('install',event=>event.waitUntil(caches.open(CACHE).then(cache=>cache.addAll(SHELL))));
self.addEventListener('activate',event=>event.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(key=>key.startsWith('skanda-shell-')&&key!==CACHE).map(key=>caches.delete(key))))));
self.addEventListener('fetch',event=>{
  const url=new URL(event.request.url);
  if(url.origin!==self.location.origin||event.request.method!=='GET')return;
  const path=url.pathname;
  const cacheable=path.endsWith('/index.html')||path.endsWith('/app.js')||path.endsWith('/styles.css')||path.endsWith('/manifest.webmanifest')||path.includes('/engine/')||path.includes('/data/');
  if(!cacheable)return;
  event.respondWith(caches.match(event.request).then(async cached=>{
    if(cached)return cached;
    const response=await fetch(event.request);
    if(response.ok){const cache=await caches.open(CACHE);cache.put(event.request,response.clone()).catch(()=>{});}
    return response;
  }));
});