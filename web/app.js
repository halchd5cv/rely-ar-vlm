const $ = selector => document.querySelector(selector);
const icon = name => `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;
const dialog = $('#dialog');
const content = $('#dialog-content');
const categories = {
  glasses: ['眼镜', '无需摘下自己的眼镜。正面对准镜头，让双眼和鼻梁完整入镜，再缓慢转头；已有镜框会保留在画面中。'],
  earrings: ['耳环', '将镜头对准脸部，把头发拨到耳后，再缓慢转头。'],
  necklace: ['项链', '让双肩和颈部一起入镜，露出领口，缓慢转动身体。'],
  ring: ['戒指', '伸出一只手，张开五指，让无名指和整个手掌清晰入镜。'],
  top: ['上衣', '让双肩、手肘和髋部一起入镜，双臂稍微离开身体。'],
  pants: ['裤子', '后退几步，让腰部、膝盖和双脚完整入镜。'],
  shoe: ['鞋', '将镜头对准下半身，让膝盖、脚踝和脚尖同时入镜。'],
};
const samples = [
  {category:'glasses', group:'accessories', name:'青透方框墨镜', part:'面部试戴'},
  {category:'top', group:'clothes', name:'撞色针织 Polo 衫', part:'上身试穿'},
  {category:'ring', group:'accessories', name:'流线银色指环', part:'手部试戴'},
];
const rejected = '❌未识别成功，换个商品试试吧';
let user = null;
let viewVersion = 0;
let releaseView = () => {};
let toastTimer;
let wardrobeVersion = 0;

function toast(message) {
  const el = $('#notice');
  clearTimeout(toastTimer);
  // Move the notice into the active dialog's top layer on browsers without popovers.
  (dialog.open ? dialog : document.body).append(el);
  el.textContent = message;
  el.hidden = false;
  toastTimer = setTimeout(() => { el.hidden = true; }, 5200);
}

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch('/api/' + path, {credentials:'same-origin', cache:'no-store', ...options});
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error('连接不上衣来服务，请检查网络后重试。');
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.error || '服务暂时无法完成请求，请稍后重试。');
    error.status = response.status;
    throw error;
  }
  return data;
}

function setUser(next) {
  user = next;
  $('#account-label').textContent = user ? '我的账号' : '登录';
}

function clearView() {
  viewVersion++;
  releaseView();
  releaseView = () => {};
  if ($('#notice').parentElement === dialog) document.body.append($('#notice'));
}

function openView(html, wide = false) {
  clearView();
  content.innerHTML = html;
  dialog.classList.toggle('mirror-dialog', wide);
  if (!dialog.open) dialog.showModal();
  const focusTarget = content.querySelector('[autofocus], input:not([type=file]), button');
  focusTarget?.focus({preventScroll:true});
  return viewVersion;
}

function closeView() {
  clearView();
  dialog.close();
  content.replaceChildren();
}

$('#close-dialog').onclick = closeView;
dialog.addEventListener('cancel', event => { event.preventDefault(); closeView(); });
dialog.addEventListener('click', event => {
  if (event.target !== dialog) return;
  const box = dialog.getBoundingClientRect();
  if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) closeView();
});

function showHelp() {
  openView(`<h2 id="dialog-title">试穿使用指引</h2>
    <ol class="guide-list"><li><div><b>拍下商品</b>一张背景简单、单件商品完整入镜的正面照即可。可以补充同款的近景照片，帮助提取纹理。</div></li>
    <li><div><b>识别品类</b>登录后上传图片。支持上衣、裤子、鞋、眼镜、耳环、项链和戒指。</div></li>
    <li><div><b>打开镜头</b>根据提示将对应部位放入画面。在均匀光线下缓慢转动，观察三维预览。</div></li></ol>
    <p class="modal-copy">也可以现场拍摄、Ctrl+V 粘贴图片或读取公开 HTTPS 图片链接。试穿时可保存照片和最长 12 秒的短片；支持的桌面浏览器可打开悬浮窗口。厚度、背面和贴合程度由照片估算，摄像头画面在设备上处理。</p>
    <button class="primary full" id="guide-upload">上传商品</button>`);
  $('#guide-upload').onclick = () => requireLogin(() => showUpload());
}
$('#help').onclick = $('#footer-help').onclick = showHelp;

const sessionReady = api('session').then(data => setUser(data.user)).catch(error => toast(error.message));

async function requireLogin(next) {
  await sessionReady;
  if (user) next();
  else showAuth(false, next);
}

function showAuth(register = false, next = null, email = '') {
  const action = register ? '创建账号' : '登录';
  const version = openView(`<div class="brand-line"><img src="/brand.svg" alt="rely"></div>
    <h2 id="dialog-title">${register ? '创建衣来账号' : '登录衣来'}</h2><p class="modal-copy">使用同一账号，在不同设备上打开你的试穿衣橱。</p>
    <form id="auth-form"><label class="field">邮箱<input name="email" type="email" required maxlength="254" autocomplete="email" placeholder="you@example.com"></label>
    <label class="field">密码<input name="password" type="password" required minlength="8" maxlength="128" autocomplete="${register ? 'new-password' : 'current-password'}" placeholder="至少 8 位"></label>
    <p class="form-error" role="alert"></p><button type="submit" class="primary full">${action}</button></form>
    <div class="form-footer">${register ? '已有账号？' : '第一次使用？'}<button class="inline-action" id="auth-mode">${register ? '去登录' : '注册账号'}</button></div>`);
  const form = $('#auth-form');
  form.elements.email.value = email;
  $('#auth-mode').onclick = () => showAuth(!register, next, form.elements.email.value);
  form.onsubmit = async event => {
    event.preventDefault();
    const submit = form.querySelector('button');
    if (submit.disabled) return;
    submit.disabled = true;
    form.querySelector('.form-error').textContent = '';
    try {
      const {user:account} = await api(register ? 'register' : 'login', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({email:form.elements.email.value.trim(), password:form.elements.password.value}),
      });
      setUser(account);
      if (location.hash === '#wardrobe') loadWardrobe();
      if (version !== viewVersion) return;
      if (next) next();
      else closeView();
    } catch (error) {
      if (version === viewVersion) form.querySelector('.form-error').textContent = error.message;
    } finally { submit.disabled = false; }
  };
}

$('#account').onclick = async () => {
  await sessionReady;
  if (!user) return showAuth();
  openView(`<h2 id="dialog-title">我的账号</h2><p class="modal-copy" id="account-email"></p><button id="logout" class="secondary full">退出登录</button>`);
  $('#account-email').textContent = user.email;
  $('#logout').onclick = async event => {
    const button = event.currentTarget;
    button.disabled = true;
    try {
      await api('logout', {method:'POST'});
      setUser(null);
      closeView();
      if (location.hash === '#wardrobe') loadWardrobe();
    } catch (error) { toast(error.message); } finally { button.disabled = false; }
  };
};

function card(name, meta, image, action) {
  const button = document.createElement('button');
  button.className = 'product-card';
  button.innerHTML = `<div class="card-photo"><img loading="lazy" alt=""></div><div class="card-caption"><div><span class="product-name"></span><small class="product-meta"></small></div><span class="arrow-dot">${icon('up-right')}</span></div>`;
  button.querySelector('img').src = image;
  button.querySelector('.product-name').textContent = name;
  button.querySelector('.product-meta').textContent = meta;
  button.onclick = action;
  return button;
}

function renderSamples(filter = 'all') {
  const list = samples.filter(item => filter === 'all' || item.group === filter);
  $('#sample-grid').replaceChildren(...list.map(item => card(item.name, categories[item.category][0] + ' · ' + item.part,
    '/media/' + item.category + '.webp', () => requireLogin(() => showUpload(item)))));
}
document.querySelectorAll('[data-filter]').forEach(button => {
  button.onclick = () => {
    document.querySelectorAll('[data-filter]').forEach(el => el.setAttribute('aria-pressed', String(button === el)));
    renderSamples(button.dataset.filter);
  };
});
renderSamples();
$('#upload').onclick = $('#closet-upload').onclick = () => requireLogin(() => showUpload());

function showUpload(sample = null) {
  const version = openView(`<h2 id="dialog-title">上传商品</h2><p class="modal-copy">选择一件商品的清晰正面照，尽量让商品完整入镜。支持拖拽或 Ctrl+V 粘贴图片。</p>
   <form id="product-form"><label class="upload-label" id="drop-zone">${icon('photo')}<img id="file-preview" alt="已选商品预览" hidden><span id="main-name">选择或拖入商品主图</span><small>JPG、PNG 或 WebP</small>
    <input aria-label="商品主图" type="file" id="main-file" accept="image/jpeg,image/png,image/webp"></label>
    <div class="upload-methods"><button type="button" class="secondary" id="take-photo">${icon('camera')}拍摄商品</button><button type="button" class="secondary" id="paste-photo">${icon('photo')}粘贴图片</button></div>
    <input type="file" id="camera-file" aria-label="拍摄商品照片" accept="image/*" capture="environment" hidden>
    <label class="field link-field">商品图片链接（选填）<input id="image-link" type="url" inputmode="url" maxlength="2048" placeholder="https://example.com/product.jpg" autocomplete="url"></label>
    <label class="detail-row">${icon('plus')}<span id="detail-name">添加同款细节照片</span><small>选填</small><input type="file" id="detail-file" aria-label="细节照片" accept="image/jpeg,image/png,image/webp"></label>
    <p class="form-error" role="alert"></p><button type="submit" id="recognize" class="primary full upload-submit" disabled>${icon('focus')}识别商品</button></form>`);
  const form = $('#product-form');
  const submit = $('#recognize');
  const errorText = form.querySelector('.form-error');
  const mainInput = $('#main-file');
  const detailInput = $('#detail-file');
  const cameraInput = $('#camera-file');
  const imageLink = $('#image-link');
  let mainFile = null, preview = '', sampleRequest = 0;
  const controller = new AbortController();
  const pasteImage = event => {
    const file = Array.from(event.clipboardData?.items || []).find(item => item.type.startsWith('image/'))?.getAsFile();
    if (!file) return;
    event.preventDefault();
    sampleRequest++;
    selectFile(file, '剪贴板中的商品图片');
  };
  document.addEventListener('paste', pasteImage);
  releaseView = () => { controller.abort(); document.removeEventListener('paste', pasteImage); if (preview) URL.revokeObjectURL(preview); };
  function selectFile(file, name = null) {
    if (!file) return;
    if (preview) URL.revokeObjectURL(preview);
    preview = URL.createObjectURL(file);
    mainFile = file;
    imageLink.value = '';
    $('#file-preview').src = preview;
    $('#file-preview').hidden = false;
    $('#drop-zone svg').style.display = 'none';
    $('#main-name').textContent = name || file.name;
    submit.disabled = false;
    errorText.textContent = '';
  }
  mainInput.onchange = () => { sampleRequest++; selectFile(mainInput.files[0]); };
  cameraInput.onchange = () => { sampleRequest++; selectFile(cameraInput.files[0], '拍摄的商品图片'); };
  detailInput.onchange = () => { $('#detail-name').textContent = detailInput.files[0]?.name || '添加同款细节照片'; };
  imageLink.oninput = () => { submit.disabled = !imageLink.value.trim(); errorText.textContent = ''; };
  $('#take-photo').onclick = () => cameraInput.click();
  $('#paste-photo').onclick = async () => {
    if (!navigator.clipboard?.read) { toast('请在弹窗内按 Ctrl+V 粘贴商品图片'); return; }
    try {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const type = item.types.find(value => value.startsWith('image/'));
        if (type) { sampleRequest++; selectFile(await item.getType(type), '剪贴板中的商品图片'); return; }
      }
      toast('剪贴板里还没有图片，请先复制商品图片');
    } catch { toast('浏览器未允许读取剪贴板，请按 Ctrl+V 粘贴'); }
  };
  const zone = $('#drop-zone');
  zone.ondragover = event => { event.preventDefault(); zone.classList.add('dragging'); };
  zone.ondragleave = () => zone.classList.remove('dragging');
  zone.ondrop = event => {
    event.preventDefault(); zone.classList.remove('dragging'); sampleRequest++;
    const file = event.dataTransfer.files[0];
    if (file) selectFile(file);
    else {
      const link = event.dataTransfer.getData('text/uri-list') || event.dataTransfer.getData('text/plain');
      if (link) { imageLink.value = link.trim(); imageLink.oninput(); }
    }
  };
  if (sample) {
    const ticket = ++sampleRequest;
    fetch('/media/' + sample.category + '.webp', {signal:controller.signal}).then(async response => {
      if (!response.ok) throw new Error();
      const blob = await response.blob();
      if (version === viewVersion && ticket === sampleRequest) selectFile(new File([blob], sample.category + '.webp', {type:'image/webp'}), sample.name);
    }).catch(() => { if (version === viewVersion) errorText.textContent = '示例读取失败，请重新选择商品图。'; });
  }
  form.onsubmit = async event => {
    event.preventDefault();
    if ((!mainFile && !imageLink.value.trim()) || submit.disabled) return;
    const detail = detailInput.files[0];
    if (mainFile && !imageLink.value.trim() && mainFile.size + (detail?.size || 0) >= 18 * 1024 * 1024) {
      errorText.textContent = '请将两张图片的总大小控制在 18 MB 以内。'; return;
    }
    submit.disabled = mainInput.disabled = detailInput.disabled = cameraInput.disabled = imageLink.disabled = true;
    $('#take-photo').disabled = $('#paste-photo').disabled = true;
    zone.ondrop = event => event.preventDefault();
    submit.textContent = imageLink.value.trim() ? '正在读取商品图片链接…' : '正在识别并提取商品外观…';
    errorText.textContent = '';
    try {
      if (imageLink.value.trim()) {
        const response = await fetch('/api/image-from-url', {method:'POST', credentials:'same-origin', cache:'no-store',
          headers:{'Content-Type':'application/json'}, body:JSON.stringify({url:imageLink.value.trim()}), signal:controller.signal});
        if (!response.ok) {
          const data = await response.json().catch(() => ({}));
          const error = new Error(data.error || '图片链接无法读取，请改用上传或粘贴图片。');
          error.status = response.status;
          throw error;
        }
        selectFile(new File([await response.blob()], 'linked-product.png', {type:'image/png'}), '来自链接的商品图片');
        submit.disabled = true;
        imageLink.disabled = true;
        submit.textContent = '正在识别并提取商品外观…';
      }
      const body = new FormData();
      body.append('image', mainFile);
      if (detail) body.append('detail', detail);
      const {product} = await api('products', {method:'POST', body, signal:controller.signal});
      if (version !== viewVersion) return;
      if (location.hash === '#wardrobe') loadWardrobe();
      showFitting(product);
      toast('✔️识别成功，当前商品为＇' + categories[product.category][0] + '＇');
    } catch (error) {
      if (version !== viewVersion) return;
      if (error.status === 401) { setUser(null); showAuth(false, () => showUpload(sample)); toast('请重新登录，再选择商品照片。'); return; }
      errorText.textContent = error.status === 422 ? rejected : error.message;
      toast(errorText.textContent);
    } finally {
      if (version === viewVersion) {
        submit.disabled = mainInput.disabled = detailInput.disabled = cameraInput.disabled = imageLink.disabled = false;
        $('#take-photo').disabled = $('#paste-photo').disabled = false;
        zone.ondrop = event => { event.preventDefault(); zone.classList.remove('dragging'); selectFile(event.dataTransfer.files[0]); };
        submit.innerHTML = icon('focus') + '识别商品';
      }
    }
  };
}

function showFitting(product) {
  const [category, instruction] = categories[product.category];
  const version = openView(`<h2 id="dialog-title">试穿${category}</h2>
    <div class="item-summary"><img id="selected-image" alt="商品主图"><div><strong>${category}</strong><small>根据照片生成的三维近似预览</small></div></div>
    <p class="modal-copy">${instruction}</p>
    <div class="camera-stage" hidden>${icon('focus')}<video muted autoplay playsinline></video><canvas aria-label="实时三维试穿画面"></canvas></div>
    <div class="info-line" role="status"><span class="indicator"></span><span id="camera-status">允许摄像头后开始试穿。</span></div>
    <div class="modal-actions"><button class="primary" id="start-camera">${icon('camera')}打开摄像头</button><button class="secondary" id="switch-camera" hidden>${icon('switch')}切换镜头</button><button class="secondary" id="save-photo" hidden>${icon('photo')}保存照片</button><button class="secondary" id="save-clip" hidden>${icon('camera')}保存短片</button><button class="secondary" id="float-view" hidden>${icon('window')}悬浮试穿</button></div>`, true);
  const stage = $('.camera-stage');
  stage.firstElementChild.classList.add('target');
  $('#selected-image').src = product.image;
  const video = stage.querySelector('video'), canvas = stage.querySelector('canvas');
  const start = $('#start-camera'), flip = $('#switch-camera'), photo = $('#save-photo'), clip = $('#save-clip'), float = $('#float-view');
  let camera = null, pending = null, facing = 'user';
  let recorder = null, recordRAF = 0, recordTimer = 0, floating = null, placeholder = null;
  const extras = visible => {
    flip.hidden = photo.hidden = clip.hidden = !visible;
    float.hidden = !visible || !window.documentPictureInPicture;
  };
  function frameCanvas() {
    const output = document.createElement('canvas');
    const scale = Math.min(1, 1280 / video.videoWidth);
    output.width = Math.round(video.videoWidth * scale);
    output.height = Math.round(video.videoHeight * scale);
    const context = output.getContext('2d');
    return {output, paint() {
      context.save();
      if (canvas.style.transform.includes('scaleX(-1)')) { context.translate(output.width, 0); context.scale(-1, 1); }
      context.drawImage(video, 0, 0, output.width, output.height);
      context.drawImage(canvas, 0, 0, output.width, output.height);
      context.restore();
    }};
  }
  async function shareFile(blob, filename, message) {
    const file = new File([blob], filename, {type:blob.type});
    try {
      if (matchMedia('(pointer: coarse)').matches && navigator.share && navigator.canShare?.({files:[file]})) {
        await navigator.share({files:[file], title:'衣来 rely 试穿'});
      } else {
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url; link.download = filename; link.click();
        setTimeout(() => URL.revokeObjectURL(url), 30000);
      }
      toast(message);
    } catch (error) { if (error.name !== 'AbortError') toast('保存失败，请重试。'); }
  }
  function stopClip(save = false) {
    if (!recorder) return;
    clearTimeout(recordTimer);
    cancelAnimationFrame(recordRAF);
    recorder.relyDiscard = !save;
    if (recorder.state !== 'inactive') recorder.stop();
    recorder = null;
    clip.classList.remove('recording');
    clip.innerHTML = icon('camera') + '保存短片';
  }
  clip.onclick = () => {
    if (recorder) { stopClip(true); return; }
    if (!camera || !window.MediaRecorder || !canvas.captureStream) { toast('当前浏览器不支持保存短片'); return; }
    const mime = ['video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find(type => MediaRecorder.isTypeSupported(type)) || '';
    const composite = frameCanvas();
    const stream = composite.output.captureStream(24);
    const chunks = [];
    try {
      recorder = new MediaRecorder(stream, mime ? {mimeType:mime, videoBitsPerSecond:3500000} : undefined);
    } catch { stream.getTracks().forEach(track => track.stop()); recorder = null; toast('当前浏览器无法保存试穿短片'); return; }
    const activeRecorder = recorder;
    recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
    recorder.onerror = () => stopClip(false);
    recorder.onstop = () => {
      stream.getTracks().forEach(track => track.stop());
      if (!activeRecorder.relyDiscard && chunks.length) {
        const type = activeRecorder.mimeType || mime || 'video/webm';
        shareFile(new Blob(chunks, {type}), `rely-${Date.now()}.${type.includes('mp4') ? 'mp4' : 'webm'}`, '试穿短片已保存');
      }
    };
    const paint = () => { if (recorder !== activeRecorder) return; composite.paint(); recordRAF = requestAnimationFrame(paint); };
    composite.paint();
    recorder.start(250);
    paint();
    clip.classList.add('recording');
    clip.textContent = '停止并保存（12 秒内）';
    recordTimer = setTimeout(() => { if (recorder === activeRecorder) stopClip(true); }, 12000);
    toast('已开始录制，最长 12 秒');
  };
  photo.onclick = () => {
    if (!camera) return;
    photo.disabled = true;
    const composite = frameCanvas();
    composite.paint();
    composite.output.toBlob(blob => {
      photo.disabled = false;
      if (blob) shareFile(blob, `rely-${Date.now()}.png`, '试穿照片已保存');
      else toast('试穿照片保存失败，请重试');
    }, 'image/png');
  };
  function restoreStage() {
    if (placeholder?.isConnected) placeholder.replaceWith(stage);
    placeholder = null;
    floating = null;
    float.innerHTML = icon('window') + '悬浮试穿';
  }
  float.onclick = async () => {
    if (floating) { floating.close(); return; }
    if (!window.documentPictureInPicture) return;
    try {
      const pip = await window.documentPictureInPicture.requestWindow({width:480, height:640});
      const style = pip.document.createElement('style');
      style.textContent = '*{box-sizing:border-box}body{margin:0;background:#18251d;width:100%;height:100%;overflow:hidden}.camera-stage{position:relative;width:100%;height:100%;overflow:hidden}.camera-stage video,.camera-stage canvas{position:absolute;inset:0;width:100%;height:100%}.target{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);width:42px;height:42px;color:#dde7db}';
      pip.document.head.append(style);
      placeholder = document.createElement('div');
      placeholder.className = 'floating-placeholder';
      placeholder.textContent = '试穿画面正在悬浮窗口中显示，可继续挑选下一件商品。';
      stage.replaceWith(placeholder);
      pip.document.body.append(stage);
      floating = pip;
      pip.addEventListener('pagehide', restoreStage, {once:true});
      float.innerHTML = icon('window') + '收回画面';
    } catch (error) { if (error.name !== 'AbortError') toast('无法打开悬浮窗口，请检查浏览器权限'); }
  };
  function stop() {
    stopClip(false);
    if (floating) floating.close();
    restoreStage();
    pending?.abort(); pending = null;
    camera?.stop(); camera = null;
  }
  const status = (message, phase) => {
    $('#camera-status').textContent = message;
    $('.indicator').dataset.state = phase;
    stage.firstElementChild.hidden = phase !== 'loading';
    if (phase === 'error') { extras(false); start.innerHTML = icon('camera') + '重新打开'; }
  };
  async function startCamera() {
    stop();
    extras(false);
    pending = new AbortController();
    const controller = pending;
    start.disabled = flip.disabled = true;
    stage.hidden = false;
    status('正在准备摄像头和跟踪模型…', 'loading');
    try {
      const {startAR} = await import('./ar.js');
      if (controller.signal.aborted) return;
      const active = await startAR({video, canvas, product, facingMode:facing, signal:controller.signal, onStatus:(message, phase) => {
        if (version === viewVersion && !controller.signal.aborted) status(message, phase);
      }});
      if (controller.signal.aborted) { active.stop(); return; }
      camera = active;
      start.innerHTML = icon('camera') + '关闭摄像头';
      extras(true);
    } catch (error) {
      if (controller.signal.aborted || version !== viewVersion) return;
      stop();
      extras(false);
      stage.hidden = true;
      start.innerHTML = icon('camera') + '重新打开';
      status(error.message || '无法启动摄像头，请检查浏览器权限。', 'error');
    } finally {
      if (version === viewVersion && (!pending || pending === controller)) start.disabled = flip.disabled = false;
    }
  }
  start.onclick = () => {
    if (!camera) { startCamera(); return; }
    stop(); stage.hidden = true; extras(false);
    start.innerHTML = icon('camera') + '打开摄像头';
    status('摄像头已关闭。', 'idle');
  };
  flip.onclick = () => { facing = facing === 'user' ? 'environment' : 'user'; startCamera(); };
  const background = () => { if (document.hidden && !floating && (camera || pending)) { stop(); stage.hidden = true; extras(false); start.disabled = false; start.innerHTML = icon('camera') + '重新打开'; status('已暂停摄像头。', 'idle'); } };
  document.addEventListener('visibilitychange', background);
  window.addEventListener('pagehide', stop);
  releaseView = () => { stop(); document.removeEventListener('visibilitychange', background); window.removeEventListener('pagehide', stop); };
}

async function loadWardrobe() {
  const version = ++wardrobeVersion;
  const area = $('#wardrobe-content');
  area.className = '';
  area.textContent = '正在读取衣橱…';
  function empty(title, description, label, action) {
    area.className = 'empty';
    area.innerHTML = icon('hanger') + '<h3></h3><p></p><button class="primary small"></button>';
    area.querySelector('h3').textContent = title;
    area.querySelector('p').textContent = description;
    const button = area.querySelector('button');
    button.textContent = label;
    button.onclick = action;
  }
  await sessionReady;
  if (version !== wardrobeVersion) return;
  if (!user) { empty('登录查看衣橱', '试穿过的商品会保存在你的账号里。', '登录衣来', () => showAuth()); return; }
  try {
    const {products} = await api('products');
    if (version !== wardrobeVersion) return;
    if (!products.length) { empty('衣橱里还没有商品', '上传第一张商品照，开始试穿。', '上传商品', () => showUpload()); return; }
    area.className = 'product-grid';
    area.replaceChildren(...products.map(product => card(categories[product.category][0], new Date(product.createdAt * 1000).toLocaleDateString('zh-CN'),
      product.image, () => showFitting(product))));
  } catch (error) {
    if (version !== wardrobeVersion) return;
    if (error.status === 401) { setUser(null); loadWardrobe(); }
    else empty('衣橱暂时无法打开', error.message, '重试', loadWardrobe);
  }
}

function navigate() {
  const wardrobe = location.hash === '#wardrobe';
  if (dialog.open) closeView();
  $('#studio').hidden = wardrobe; $('#wardrobe').hidden = !wardrobe;
  $('#nav-studio').toggleAttribute('aria-current', !wardrobe);
  $('#nav-wardrobe').toggleAttribute('aria-current', wardrobe);
  $(wardrobe ? '#nav-wardrobe' : '#nav-studio').setAttribute('aria-current','page');
  if (wardrobe) loadWardrobe();
  else { wardrobeVersion++; $('#wardrobe-content').replaceChildren(); }
  if (location.hash === '#examples') $('#examples').scrollIntoView();
  else window.scrollTo({top:0,behavior:'instant'});
}
window.addEventListener('hashchange', navigate);
navigate();
if ('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js').catch(() => {});
