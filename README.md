# 衣来 rely

跨平台 AR 试穿工作室：登录账号后上传商品图片，自动识别品类，再在摄像头画面中进行实时三维试穿。网页、Android、iOS 连接同一部署服务端时，共用账号与衣橱，并在设备本地运行同一套试穿引擎。

## 效果示意

### 端到端系统流程

```mermaid
flowchart LR
  A["1. 商品图片上传（主图 / 细节图）"] --> B["2. 开放集品类识别（7 类商品 / 未知拒识）"]
  B -- "未知物品" --> R["自动拒识并提示更换商品"]
  B -- "已知品类" --> C["3. 单图轮廓提取与颜色纹理估计"]
  C --> D["4. 本地 MediaPipe 关键点跟踪与光照估计"]
  D --> E["5. Three.js 实时三维试穿与跨端衣橱保存"]
```

### 界面与核心效果展示

**桌面端试穿工作室首页**：包含品牌导航、引导区以及可按品类筛选的示例商品卡片。

![桌面端试穿工作室首页](docs/assets/readme/01-studio-home.png)

| 开放集未知品自动拒识 | 实时三维 AR 试穿（面部关键点跟踪） |
|---|---|
| ![开放集未知品拒识效果](docs/assets/readme/02-ood-rejection.png) | ![实时三维 AR 眼镜试穿效果](docs/assets/readme/03-ar-tryon-live.png) |
| 上传非目标品类图片（如咖啡杯 `09-other-mug.jpg`）时触发拒识，提示 `❌未识别成功，换个商品试试吧`，避免生成错误三维模型。 | 上传眼镜商品图识别成功后，结合本地 MediaPipe 人脸关键点与光照估计，将参数化三维镜架实时叠加至模拟摄像头画面（`正在实时试穿`），支持拍照、录屏与悬浮窗。 |

| 跨端账号衣橱持久化 | 移动端自适应界面（390×844） |
|---|---|
| ![我的衣橱持久化列表](docs/assets/readme/04-wardrobe.png) | ![移动端响应式界面](docs/assets/readme/05-mobile-pwa.png) |
| 识别通过的商品自动保存缩略图与品类记录至当前账号衣橱，跨设备登录同一服务端可直接复用试穿。 | 面向手机浏览器与 PWA 的自适应排版，支持直接调用系统相册或摄像头拍摄上传与本地试穿。 |

> 说明：以上截图均由当前分支服务与前端页面在本地自动化浏览器（Microsoft Edge + 模拟摄像头视频流）下实机运行截取；三维预览由单张商品图片估计轮廓与材质驱动，已有佩戴物会保留在画面中（详见文末边界说明）。

## 已实现功能

- 手写体 `rely` 图标与启动加载动画，沿用 `reference/yishuzi-art.png` 的视觉风格。手写体仅用于品牌，不包含手绘服装设计流程。
- 邮箱注册、登录、退出；连接同一部署服务端并登录同一账号时，可访问自己的衣橱。
- 商品主图可通过相册选择、拖拽到页面、现场拍摄或粘贴剪贴板图片上传，支持补充同款细节图以改善纹理还原。服务端会校验图片格式与尺寸，并将图片保存在当前账号的衣橱中。
- 自动识别上衣、裤子、鞋、耳环、项链、戒指、眼镜；无法判断时拒绝生成错误的试穿商品。
- 顶部弹窗反馈：`✔️识别成功，当前商品为＇商品种类＇` / `❌未识别成功，换个商品试试吧`。
- 基于 MediaPipe 面部、手部、人体关键点跟踪和 Three.js 实时渲染的 AR 试穿；不是把商品图片直接覆盖到视频上。
- 根据视频画面实时估计环境亮度、色温和主光方向线索，并通过基于人体、脸部和手部关键点构造的几何遮挡代理处理前后关系。
- 试穿照片和最长 12 秒短视频保存；支持 Document Picture-in-Picture 的 Chrome/Edge 等桌面浏览器可悬浮试穿并继续浏览其他标签页。
- 衣橱缩略图与商品记录保存，试穿照片和短片可下载到本地；移动端适配，并在摄像头关闭或页面切到后台时释放设备资源。

## 使用步骤

1. 启动服务并打开网页版，或安装 PWA / 手机壳；注册或登录账号。
2. 上传一张商品主图：从相册选择、拖入页面、直接拍摄或粘贴剪贴板图片；需要时再补充同款细节图。
3. 等待自动识别，页面顶部弹窗会提示识别结果。
4. 进入实时试穿，正对摄像头并保持光线充足；可随时拍照或录制短片。
5. 上传商品会保存在衣橱中。连接同一部署服务端并登录同一账号时，可从其他设备查看。

## 运行网页版

需要 Python 3.11 或更高版本。在项目根目录执行：

```bash
python -m venv .venv
# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tools/setup-model.py
.venv\Scripts\python.exe server.py
# macOS / Linux 将上述解释器路径换成 .venv/bin/python
```

打开 <http://127.0.0.1:8787>。首次安装模型会从 Hugging Face 和 GitHub 下载约 155 MB 的权重，脚本会逐个校验 SHA-256。模型位于 `.rely-models/`，账号和衣橱位于 `.rely-data/`，两者都不应提交到版本库。

可用参数：

```bash
python server.py --host 0.0.0.0 --port 8787
python server.py --cert your-cert.pem --key your-key.pem
```

摄像头在非 localhost 环境下需要 HTTPS。局域网或公网部署时，请使用有效证书直接启动，或反向代理到本服务。账号 Cookie 默认使用 `HttpOnly`、`SameSite=Lax`；HTTPS 部署可设置 `RELY_SECURE_COOKIE=1`。

## 手机与桌面端

- **网页版**：Chrome、Edge、Safari 等现代浏览器直接访问；支持响应式布局。
- **可安装网页应用（PWA）**：iOS/iPadOS 通过 Safari“添加到主屏幕”，Android 通过 Chrome“安装应用”，Windows/macOS/Linux 可通过 Chrome 或 Edge 安装为独立窗口。
- **Android**：`mobile/android/` 提供原生 WebView 壳，支持系统图片选择器、摄像头权限和服务地址配置。
- **iOS**：`mobile/ios/` 提供 WKWebView 壳，支持摄像头权限、安全区内布局和服务地址配置。

详细安装、连接与构建步骤见 [mobile/README.md](mobile/README.md)。连接同一部署服务端时，所有端共用账号和衣橱数据。上传图片与识别在服务端完成，摄像头跟踪和 AR 渲染在用户设备本地完成。

## 测试

```bash
# 服务端单元测试
.venv/Scripts/python.exe -m pytest tests/test_server.py

# 完整 UI 冒烟测试（需额外安装 playwright；Windows 可复用已安装的 Edge）
.venv/Scripts/python.exe -m pip install playwright
.venv/Scripts/python.exe tests/browser_smoke.py

# 七个品类的 AR 跟踪测试，需要 Node Playwright 与脸、手、全身测试照片
node tests/ar-smoke.mjs face.jpg hand.jpg body.jpg
```

UI 冒烟测试会验证注册登录、失败/成功弹窗、上传识别、AR 跟踪、遮挡丢失后的状态切换、摄像头释放和衣橱持久化。设置 `RELY_QA_OUTPUT=<目录>` 可保存截图。

## 目录结构

```text
server.py                 Flask 账号、会话、商品上传和资源接口
product_vision.py         CLIP 零样本分类、轮廓提取、颜色与纹理分析
web/                      响应式网页、PWA、AR 渲染与本地跟踪模型
mobile/                   Android 与 iOS 原生壳及构建说明
docs/                     系统效果示意图与研究文档
reference/                设计与图标参考
tools/setup-model.py      模型下载和校验
tests/                    服务端、浏览器和 AR 自动化测试
.rely-data/               本地账号与衣橱数据库（运行时生成）
.rely-models/             商品识别与轮廓模型（安装时下载）
```

## 当前边界与后续工作

- 所有试穿都从用户上传的商品图片开始：由单张照片估计轮廓、颜色和纹理，再驱动参数化三维模型。它能随姿态、角度、光照和部分遮挡实时变化，但不等同于多视角摄影测量或神经重建级的照片级还原；背面与厚度仍属于估算。补充细节图主要改善材质，不会自动恢复完整背面几何。
- 图片格式支持 JPEG、PNG、WebP，AVIF 是否可用取决于所装 Pillow 的解码支持；单次上传请求上限 18 MB。图片保存在当前服务的衣橱数据库中，识别也在服务端完成。
- 用户无需摘下自己的近视眼镜即可试戴，AR 镜架会叠加在面部前方。系统目前不会移除已佩戴商品，也不会对移除后的皮肤区域做人脸/人体图像修复，因此原镜框和 AR 镜框可能同时出现在画面中；如需“原镜框消失”的替换效果，后续需要引入实时人脸修复模型。
- 网页和手机壳代码已完成。Android/iOS 发布包仍需分别在 Android Studio、Xcode 中签名构建，并在真实设备上验收摄像头帧率、发热、遮挡和复杂光线表现。
- 若需更高保真度，后续可增加多角度重建、布料物理、真实尺寸标定和 ARCore/ARKit 原生渲染路径；这些不是当前 WebGL 版本的既有能力。
- 当前提供单账号衣橱的基础功能，尚未实现商品删除/重命名、账号注销及关联数据清理、分享试穿照片、生产级多区域云同步和多用户社交功能。商品删除、账号注销及关联数据清理属于正式发布前必须补齐的能力。
