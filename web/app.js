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
    <p class="modal-copy">厚度、背面和贴合程度由照片估算。摄像头画面在设备上处理。</p>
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
  const version = openView(`<h2 id="dialog-title">上传商品</h2><p class="modal-copy">选择一件商品的清晰正面照，尽量让商品完整入镜。</p>
    <form id="product-form"><label class="upload-label" id="drop-zone">${icon('photo')}<img id="file-preview" alt="已选商品预览" hidden><span id="main-name">选择或拖入商品主图</span><small>JPG、PNG 或 WebP</small>
    <input aria-label="商品主图" type="file" id="main-file" accept="image/jpeg,image/png,image/webp"></label>
    <label class="detail-row">${icon('plus')}<span id="detail-name">添加同款细节照片</span><small>选填</small><input type="file" id="detail-file" aria-label="细节照片" accept="image/jpeg,image/png,image/webp"></label>
    <p class="form-error" role="alert"></p><button type="submit" id="recognize" class="primary full upload-submit" disabled>${icon('focus')}识别商品</button></form>`);
  const form = $('#product-form');
  const submit = $('#recognize');
  const errorText = form.querySelector('.form-error');
  const mainInput = $('#main-file');
  const detailInput = $('#detail-file');
  let mainFile = null, preview = '', sampleRequest = 0;
  const controller = new AbortController();
  releaseView = () => { controller.abort(); if (preview) URL.revokeObjectURL(preview); };
  function selectFile(file, name = null) {
    if (!file) return;
    if (preview) URL.revokeObjectURL(preview);
    preview = URL.createObjectURL(file);
    mainFile = file;
    $('#file-preview').src = preview;
    $('#file-preview').hidden = false;
    $('#drop-zone svg').style.display = 'none';
    $('#main-name').textContent = name || file.name;
    submit.disabled = false;
    errorText.textContent = '';
  }
  mainInput.onchange = () => { sampleRequest++; selectFile(mainInput.files[0]); };
  detailInput.onchange = () => { $('#detail-name').textContent = detailInput.files[0]?.name || '添加同款细节照片'; };
  const zone = $('#drop-zone');
  zone.ondragover = event => { event.preventDefault(); zone.classList.add('dragging'); };
  zone.ondragleave = () => zone.classList.remove('dragging');
  zone.ondrop = event => { event.preventDefault(); zone.classList.remove('dragging'); sampleRequest++; selectFile(event.dataTransfer.files[0]); };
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
    if (!mainFile || submit.disabled) return;
    const detail = detailInput.files[0];
    if (mainFile.size + (detail?.size || 0) >= 18 * 1024 * 1024) {
      errorText.textContent = '请将两张图片的总大小控制在 18 MB 以内。'; return;
    }
    const body = new FormData();
    body.append('image', mainFile);
    if (detail) body.append('detail', detail);
    submit.disabled = mainInput.disabled = detailInput.disabled = true;
    zone.ondrop = event => event.preventDefault();
    submit.textContent = '正在识别并提取商品外观…';
    errorText.textContent = '';
    try {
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
        submit.disabled = mainInput.disabled = detailInput.disabled = false;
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
    <div class="modal-actions"><button class="primary" id="start-camera">${icon('camera')}打开摄像头</button><button class="secondary" id="switch-camera" hidden>${icon('switch')}切换镜头</button></div>`, true);
  const stage = $('.camera-stage');
  stage.firstElementChild.classList.add('target');
  $('#selected-image').src = product.image;
  const video = stage.querySelector('video'), canvas = stage.querySelector('canvas');
  const start = $('#start-camera'), flip = $('#switch-camera');
  let camera = null, pending = null, facing = 'user';
  function stop() {
    pending?.abort(); pending = null;
    camera?.stop(); camera = null;
  }
  const status = (message, phase) => {
    $('#camera-status').textContent = message;
    $('.indicator').dataset.state = phase;
    stage.firstElementChild.hidden = phase !== 'loading';
  };
  async function startCamera() {
    stop();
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
      flip.hidden = false;
    } catch (error) {
      if (controller.signal.aborted || version !== viewVersion) return;
      stop();
      stage.hidden = true; flip.hidden = true;
      start.innerHTML = icon('camera') + '重新打开';
      status(error.message || '无法启动摄像头，请检查浏览器权限。', 'error');
    } finally {
      if (version === viewVersion && (!pending || pending === controller)) start.disabled = flip.disabled = false;
    }
  }
  start.onclick = () => {
    if (!camera) { startCamera(); return; }
    stop(); stage.hidden = true; flip.hidden = true;
    start.innerHTML = icon('camera') + '打开摄像头';
    status('摄像头已关闭。', 'idle');
  };
  flip.onclick = () => { facing = facing === 'user' ? 'environment' : 'user'; startCamera(); };
  const background = () => { if (document.hidden && (camera || pending)) { stop(); stage.hidden = true; flip.hidden = true; start.disabled = false; start.innerHTML = icon('camera') + '重新打开'; status('已暂停摄像头。', 'idle'); } };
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
