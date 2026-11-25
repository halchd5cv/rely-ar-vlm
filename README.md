# 衣来 rely

跨平台 AR 试穿工作室：登录账号后上传商品照片，自动识别品类，再在摄像头画面中进行实时三维试穿。网页、Android、iOS 共用同一套账号、衣橱和试穿引擎。

## 已实现功能

- 手写体 `rely` 图标与启动加载动画，沿用 `reference/yishuzi-art.png` 的视觉风格。
- 邮箱注册、登录、退出；同一账号跨设备同步衣橱。
- 商品主图可通过相册文件、拖拽、现场拍摄、剪贴板粘贴或公开 HTTPS 图片链接添加，支持补充同款细节图以改善纹理还原。链接读取仅允许公网地址、限制跳转与文件大小，并重新执行图片校验。
- 自动识别上衣、裤子、鞋、耳环、项链、戒指、眼镜；无法判断时拒绝生成错误的试穿商品。
- 顶部弹窗反馈：`✔️识别成功，当前商品为＇商品种类＇` / `❌未识别成功，换个商品试试吧`。
- 基于 MediaPipe 面部、手部、人体关键点跟踪和 Three.js 实时渲染的 AR 试穿；不是把商品图片直接覆盖到视频上。
- 根据视频画面估计环境光颜色和方向，并通过深度遮挡网格处理手指、脸部和四肢的遮挡关系。
- 试穿照片和最长 12 秒短视频保存；支持 Document Picture-in-Picture 的 Chrome/Edge 等桌面浏览器可悬浮试穿并继续浏览其他标签页。
- 衣橱缩略图、试穿记录保存与移动端适配；摄像头关闭或页面切到后台时释放设备资源。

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

详细安装、连接与构建步骤见 [mobile/README.md](mobile/README.md)。所有端共用服务端账号和衣橱数据，上传图片与识别在服务端完成，摄像头跟踪和 AR 渲染在用户设备本地完成。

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
web/                     响应式网页、PWA、AR 渲染与本地跟踪模型
mobile/                  Android 与 iOS 原生壳及构建说明
reference/               设计与图标参考
tools/setup-model.py     模型下载和校验
tests/                   服务端、浏览器和 AR 自动化测试
.rely-data/              本地账号与衣橱数据库（运行时生成）
.rely-models/            商品识别与轮廓模型（安装时下载）
```

## 当前边界与后续工作

- 当前三维试穿由单张照片估计轮廓、颜色和纹理，再驱动参数化三维模型。它能随姿态、角度、光照和部分遮挡实时变化，但不等同于多视角摄影测量或神经重建级的照片级还原；背面与厚度仍属于估算。补充细节图主要改善材质，不会自动恢复完整背面几何。
- 用户无需摘下自己的近视眼镜即可试戴，AR 镜架会叠加在面部前方。系统目前不会移除已佩戴商品，也不会对移除后的皮肤区域做人脸/人体图像修复，因此原镜框和 AR 镜框可能同时出现在画面中；如需“原镜框消失”的替换效果，后续需要引入实时人脸修复模型。
- 网页和手机壳代码已完成。Android/iOS 发布包仍需分别在 Android Studio、Xcode 中签名构建，并在真实设备上验收摄像头帧率、发热、遮挡和复杂光线表现。
- 若需更高保真度，后续可增加多角度重建、布料物理、真实尺寸标定和 ARCore/ARKit 原生渲染路径；这些不是当前 WebGL 版本的既有能力。
- 当前提供单账号衣橱的基础功能，尚未实现商品删除/重命名、分享试穿照片、云端托管运维和多用户社交功能。
