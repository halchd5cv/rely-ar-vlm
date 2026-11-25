// Only handle a failed navigation to the app. Account and product data stay out of Cache Storage.
self.addEventListener("fetch", event => {
  const {request} = event;
  const url = new URL(request.url);
  if (request.mode !== "navigate" || request.method !== "GET" ||
      url.origin !== self.location.origin || url.pathname !== "/") return;

  event.respondWith(fetch(request).catch(() => new Response(
    `<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>衣来</title>
    <style>body{margin:0;display:grid;min-height:100dvh;place-items:center;background:#f9fbf6;color:#192c22;font:16px/1.7 system-ui}main{padding:28px}a{color:#106943}</style>
    <main><h1>暂时连接不上衣来</h1><p>请检查网络连接，再打开试衣间。</p><a href="/">重新连接</a></main></html>`,
    {status: 503, headers: {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store"}}
  )));
});
