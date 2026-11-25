// node tests/ar-smoke.mjs <face photo> <hand photo> <full-body photo>
// Requires Playwright and Chromium. Set PLAYWRIGHT_PATH / CHROMIUM_PATH for a bundled install.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname } from 'node:path';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const [face, hand, pose] = process.argv.slice(2);
assert(face && hand && pose, 'Pass face, hand and full-body reference photos');
const fixtures = { face, hand, pose };
const mime = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm' };
const server = createServer(async (req, res) => {
  try {
    const path = new URL(req.url, 'http://localhost').pathname;
    if (path === '/') {
      res.setHeader('Content-Type', 'text/html');
      return res.end('<video style="width:400px;height:400px"></video><canvas style="width:400px;height:400px"></canvas>');
    }
    let file = fixtures[path.slice(1)];
    if (!file) {
      const root = new URL('../web/', import.meta.url);
      file = new URL('.' + path, root);
      if (!file.href.startsWith(root.href)) throw Error('Invalid path');
    }
    res.setHeader('Content-Type', mime[extname(path)] || 'application/octet-stream');
    res.end(await readFile(file));
  } catch { res.writeHead(404).end(); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
let browser;
try {
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined, headless: true,
    args: ['--autoplay-policy=no-user-gesture-required', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage();
  page.on('pageerror', e => console.error(e.message));
  page.on('console', e => { if (e.type() === 'error' || e.type() === 'warning') console.error(e.text().slice(0, 220)); });
  await page.goto('http://127.0.0.1:' + server.address().port);
  for (const [category, picture] of Object.entries({ glasses: 'face', earrings: 'face', ring: 'hand', top: 'pose', pants: 'pose', shoe: 'pose', necklace: 'pose' })) {
    const outcome = await page.evaluate(async ({ category, picture }) => {
      const { startAR } = await import('/ar.js');
      const source = document.createElement('canvas'), ctx = source.getContext('2d');
      const image = new Image();
      image.src = '/' + picture;
      await image.decode();
      const ratio = Math.min(1, 640 / Math.max(image.width, image.height));
      source.width = Math.round(image.width * ratio); source.height = Math.round(image.height * ratio);
      let blank = false;
      const paint = () => {
        ctx.fillStyle = '#aaa'; ctx.fillRect(0, 0, source.width, source.height);
        if (!blank) ctx.drawImage(image, 0, 0, source.width, source.height);
      };
      paint();
      const interval = setInterval(paint, 58);
      const stream = source.captureStream(16);
      navigator.mediaDevices.getUserMedia = async () => stream;
      let tracking = '', state = '', session;
      const waitUntil = async (condition, timeout) => {
        const end = performance.now() + timeout;
        while (performance.now() < end) {
          if (condition()) return;
          await new Promise(resolve => setTimeout(resolve, 65));
        }
        throw Error(category + ': timeout, last status ' + tracking + ' ' + state);
      };
      const canvas = document.querySelector('canvas'), video = document.querySelector('video');
      canvas.style.height = video.style.height = Math.round(400 * source.height / source.width) + 'px';
      const sample = () => new Promise(resolve => requestAnimationFrame(() => {
        const gl = canvas.getContext('webgl2');
        const rgba = new Uint8Array(canvas.width * canvas.height * 4);
        gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
        let pixels = 0;
        for (let i = 3; i < rgba.length; i += 4) if (rgba[i] > 8) pixels++;
        resolve(pixels);
      }));
      try {
        session = await startAR({ video, canvas, product: { category, color: '#df5f29', secondary: '#ffd06c',
          shape: { aspect: 2.45, widths: Array(9).fill(0.8), contours: [] } },
          onStatus: (text, phase) => { tracking = text; state = phase; } });
        await waitUntil(() => state === 'tracking', 18000);
        const drawn = await sample();
        blank = true;
        await waitUntil(() => state === 'searching', 13000);
        const lost = await sample();
        session.stop();
        return { drawn, lost, ended: stream.getTracks().every(t => t.readyState === 'ended') };
      } finally { clearInterval(interval); session?.stop(); }
    }, { category, picture });
    console.log(category, outcome);
    assert(outcome.drawn >= 4 && outcome.lost === 0 && outcome.ended, category + ' failed');
  }
} finally { await browser?.close(); server.closeAllConnections(); server.close(); }
