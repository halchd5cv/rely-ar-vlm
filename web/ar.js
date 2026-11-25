import * as T from './vendor/three/three.module.min.js';
import { makeGarment } from './garments.js';
import { loadTracker } from './tracker.js';

const guides = {
  glasses: '无需摘下自己的眼镜，请让整张脸进入画面，再缓缓转头',
  earrings: '请露出双耳，让整张脸进入画面',
  ring: '请伸开一只手，让手掌和手指完整入镜',
  necklace: '请让头部、颈部和双肩同时入镜',
  top: '请后退半步，让双肩、手臂和髋部入镜',
  pants: '请让腰部、双膝和脚踝完整入镜',
  shoe: '请让下半身入镜，侧转脚掌露出鞋尖和脚跟',
};
const required = { top: [11, 12, 23, 24], pants: [23, 24, 25, 26, 27, 28], necklace: [7, 8, 11, 12] };
const aborted = () => new DOMException('已关闭试穿', 'AbortError');

function visible(points, category) {
  if (!points.length) return false;
  // The face and hand tasks return zero in the unused per-point visibility field.
  const pose = required[category] || category === 'shoe';
  const check = index => {
    const p = points[index];
    return p && (!pose || (p.visibility ?? 1) >= 0.47) && p.x > -0.08 && p.x < 1.08 && p.y > -0.08 && p.y < 1.08;
  };
  if (category === 'shoe') return [27, 29, 31].every(check) || [28, 30, 32].every(check);
  const anchors = required[category] || (category === 'ring' ? [0, 13, 14] : [33, 263, 152]);
  return anchors.every(check);
}

// Fall back to the main thread on browsers without a usable worker WebGL context.
async function detector(kind, receive, failed, signal) {
  if (window.Worker && window.OffscreenCanvas && window.createImageBitmap) {
    const worker = new Worker(new URL('./tracker-worker.js', import.meta.url));
    const terminate = () => worker.terminate();
    signal.addEventListener('abort', terminate, { once: true });
    try {
      await new Promise((resolve, reject) => {
        const abort = () => reject(aborted());
        const finish = callback => event => {
          clearTimeout(timeout);
          signal.removeEventListener('abort', abort);
          callback(event);
        };
        const timeout = setTimeout(finish(() => reject(new Error('跟踪引擎初始化超时'))), 25000);
        signal.addEventListener('abort', abort, { once: true });
        worker.onmessage = finish(({ data }) => data.ready ? resolve() : reject(new Error(data.error)));
        worker.onerror = finish(reject);
        worker.postMessage({ kind });
      });
      let busy = false;
      worker.onmessage = ({ data }) => {
        busy = false;
        if (data.error) failed(new Error(data.error));
        else receive(data.points);
      };
      worker.onerror = failed;
      return {
        async frame(video, time) {
          if (busy) return;
          busy = true;
          try {
            const ratio = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
            const frame = await createImageBitmap(video, { resizeWidth: Math.round(video.videoWidth * ratio), resizeHeight: Math.round(video.videoHeight * ratio) });
            if (signal.aborted) frame.close();
            else worker.postMessage({ frame, time }, [frame]);
          } catch (error) {
            busy = false;
            if (!signal.aborted) failed(error);
          }
        },
        close: terminate,
      };
    } catch (error) {
      terminate();
      if (signal.aborted) throw aborted();
    }
  }
  const task = await loadTracker(kind);
  if (signal.aborted) { task.close(); throw aborted(); }
  return { frame: (video, time) => receive(task.detect(video, time)), close: task.close };
}

function lighting(scene) {
  const fill = new T.HemisphereLight(0xfff8ee, 0xa29f95, 1.4);
  const key = new T.DirectionalLight(0xffffff, 1.6);
  key.position.set(-0.5, 0.8, 1.4);
  scene.add(fill, key);
  const sample = document.createElement('canvas');
  sample.width = 12;
  sample.height = 8;
  const context = sample.getContext('2d', { willReadFrequently: true });
  return video => {
    context.drawImage(video, 0, 0, 12, 8);
    const pixels = context.getImageData(0, 0, 12, 8).data;
    let red = 0, green = 0, blue = 0, horizontal = 0, vertical = 0;
    for (let i = 0; i < 96; i++) {
      const r = pixels[i * 4], g = pixels[i * 4 + 1], b = pixels[i * 4 + 2];
      red += r; green += g; blue += b;
      const lum = (r * 0.21 + g * 0.72 + b * 0.07) / 255;
      horizontal += lum * ((i % 12) / 5.5 - 1);
      vertical += lum * (1 - Math.floor(i / 12) / 3.5);
    }
    const light = (red + green + blue) / (96 * 3 * 255);
    const max = Math.max(1, red, green, blue);
    key.color.lerp(new T.Color(0.65 + 0.35 * red / max, 0.65 + 0.35 * green / max, 0.65 + 0.35 * blue / max), 0.28);
    key.position.lerp(new T.Vector3(horizontal * 0.16, 0.3 + vertical * 0.15, 1.2), 0.28);
    fill.intensity = T.MathUtils.lerp(fill.intensity, 0.32 + 1.75 * light, 0.25);
    key.intensity = T.MathUtils.lerp(key.intensity, 0.35 + 2.2 * light, 0.25);
    return light;
  };
}

async function photoTexture(url) {
  if (!url) return null;
  const texture = await new T.TextureLoader().loadAsync(url);
  texture.colorSpace = T.SRGBColorSpace;
  return texture;
}

export async function startAR({ video, canvas, product, onStatus = () => {}, facingMode = 'user', signal }) {
  if (!guides[product.category]) throw new Error('当前商品类别暂不支持试穿');
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('请使用 HTTPS 或本机 localhost 打开衣来，并允许摄像头访问');
  const scope = new AbortController();
  let stream, tracker, renderer, garment, raf, statusText = '', textures = [];
  const scene = new T.Scene();
  function status(message, state) {
    if (message !== statusText) { statusText = message; onStatus(message, state); }
  }
  function stop() {
    if (scope.signal.aborted) return;
    scope.abort();
    signal?.removeEventListener('abort', stop);
    document.removeEventListener('visibilitychange', visibility);
    window.removeEventListener('pagehide', ended);
    canvas.removeEventListener('webglcontextlost', failed);
    cancelAnimationFrame(raf);
    tracker?.close();
    if (video.srcObject === stream) { video.pause(); video.srcObject = null; }
    for (const track of stream?.getTracks() || []) { track.removeEventListener('ended', ended); track.stop(); }
    scene.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
    garment?.materials.forEach(m => m.dispose());
    textures.forEach(t => t?.dispose());
    if (renderer) {
      if (!renderer.getContext().isContextLost()) renderer.clear();
      renderer.dispose();
    }
  }
  function ended() {
    if (scope.signal.aborted) return;
    stop();
    status('摄像头已关闭，可重新开始试穿', 'error');
  }
  function visibility() {
    // Moving the fitting stage into an always-on-top window must not pause it
    // when the user keeps browsing in another tab.
    if (document.visibilityState === 'hidden' && canvas.ownerDocument === document) ended();
  }
  function failed(error) {
    if (scope.signal.aborted) return;
    console.warn('Rely tracking stopped', error);
    stop();
    status('设备上的实时跟踪已中断，请重新打开试穿', 'error');
  }
  const active = () => { if (scope.signal.aborted) throw aborted(); };
  if (signal?.aborted) throw aborted();
  signal?.addEventListener('abort', stop, { once: true });
  try {
    status('正在打开摄像头…', 'loading');
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: {
      facingMode: { ideal: facingMode }, width: { ideal: 960 }, height: { ideal: 720 }, frameRate: { ideal: 30 },
    } });
    if (scope.signal.aborted) { stream.getTracks().forEach(t => t.stop()); throw aborted(); }
    stream.getVideoTracks()[0].addEventListener('ended', ended, { once: true });
    document.addEventListener('visibilitychange', visibility);
    window.addEventListener('pagehide', ended, { once: true });
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    const mirror = (stream.getVideoTracks()[0].getSettings().facingMode || facingMode) === 'user';
    video.style.objectFit = 'cover';
    video.style.objectPosition = 'center';
    video.style.transform = canvas.style.transform = mirror ? 'scaleX(-1)' : 'none';
    await video.play();
    active();
    status('正在加载本机跟踪模型…', 'loading');
    renderer = new T.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: 'high-performance' });
    canvas.addEventListener('webglcontextlost', failed);
    renderer.setClearColor(0x000000, 0);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.6));
    const camera = new T.OrthographicCamera(0, 1, 1, 0, 0.1, 20000);
    camera.position.z = 8000;
    const updateLight = lighting(scene);
    for (const url of [product.texture, product.category === 'top' && product.frontTexture]) {
      const t = await photoTexture(url);
      if (scope.signal.aborted) { t?.dispose(); throw aborted(); }
      textures.push(t);
    }
    garment = makeGarment(product, ...textures);
    scene.add(garment.object);
    garment.object.visible = false;
    let points = [], lastDetection = -Infinity, pointsAt = -Infinity, lastVideoTime = -1;
    let projected = [], light = 0.5, lightAt = -Infinity, dimensions = '', lastDraw = 0, changed = false;
    const kind = ['earrings', 'glasses'].includes(product.category) ? 'face' : product.category === 'ring' ? 'hand' : 'pose';
    tracker = await detector(kind, result => { points = result; pointsAt = performance.now(); changed = true; }, failed, scope.signal);
    if (scope.signal.aborted) { tracker.close(); throw aborted(); }
    const draw = now => {
      if (scope.signal.aborted) return;
      try {
        const vw = video.videoWidth, vh = video.videoHeight, w = canvas.clientWidth, h = canvas.clientHeight;
        if (video.readyState >= 2 && vw && vh && w && h) {
          const size = [vw, vh, w, h].join('/');
          if (size !== dimensions) {
            const scale = Math.max(w / vw, h / vh);
            camera.left = (vw - w / scale) / 2; camera.right = vw - camera.left;
            camera.bottom = (vh - h / scale) / 2; camera.top = vh - camera.bottom;
            camera.updateProjectionMatrix();
            renderer.setSize(w, h, false);
            projected = [];
            dimensions = size;
          }
          if (now - lastDetection >= 36 && lastVideoTime !== video.currentTime) {
            lastDetection = now; lastVideoTime = video.currentTime;
            tracker.frame(video, now);
          }
          if (scope.signal.aborted) return;
          if (now - lightAt > 260) { light = updateLight(video); lightAt = now; }
          const seen = now - pointsAt < 500 && visible(points, product.category);
          if (seen && (changed || now - lastDraw > 14)) {
            const dt = Math.min(100, Math.max(1, now - lastDraw));
            const smoothing = 1 - Math.exp(-dt / 34);
            const target = new T.Vector3();
            points.forEach((p, i) => {
              target.set(p.x * vw, (1 - p.y) * vh, -p.z * vw);
              if (!projected[i]) projected[i] = target.clone();
              else projected[i].lerp(target, smoothing);
              projected[i].visibility = p.visibility ?? 1;
            });
            garment.update(projected);
            lastDraw = now; changed = false;
          }
          if (!seen) projected = [];
          garment.object.visible = seen;
          status(light < 0.095 ? '光线偏暗，请面向光源' : seen ? '正在实时试穿' : guides[product.category], seen ? 'tracking' : 'searching');
          renderer.render(scene, camera);
        }
        raf = requestAnimationFrame(draw);
      } catch (error) { failed(error); }
    };
    status(guides[product.category], 'searching');
    raf = requestAnimationFrame(draw);
    return { stop };
  } catch (error) {
    const wasStopped = scope.signal.aborted;
    stop();
    if (wasStopped) throw aborted();
    if (error.name === 'NotAllowedError') throw new Error('摄像头权限未开启，请在浏览器或系统设置中允许访问');
    if (error.name === 'NotFoundError') throw new Error('没有找到可用的摄像头');
    if (error.name === 'NotReadableError') throw new Error('摄像头可能正被其他应用使用，请关闭后再试');
    throw error;
  }
}
