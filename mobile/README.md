# 在手机和电脑上使用衣来

安卓、iPhone 和电脑访问同一个衣来站点，同一账号的商品列表由服务端保存。手机需要可以访问的 HTTPS 地址和设备信任的证书，手机上的 localhost 指向手机自己。

## 从浏览器安装

- iPhone 或 iPad 用 Safari 打开部署好的站点，在分享菜单中选择“添加到主屏幕”。若出现“作为网页 App 打开”，保持开启。
- 安卓用 Chrome 打开站点，在浏览器菜单中选择“安装应用”或“添加到主屏幕”。
- Windows、macOS 和 Linux 都可以直接访问网页版。使用支持安装的桌面版 Chrome 或 Edge 时，也可以从地址栏或菜单安装为独立窗口。

第一次进入试穿时允许使用摄像头。账号登录、上传和识别均需连接衣来服务。主屏幕图标和启动动画沿用 reference/yishuzi-art.png 的绿色字形。

## 首次连接自建服务

1. 按项目根目录的 README 启动衣来服务，再将自己的 HTTPS 域名反向代理到该服务。手机需要能解析并访问该域名，证书需要受手机信任。
2. 先在手机浏览器中打开该域名，确认出现衣来页面。首次启动手机 App 时，在“连接衣来试衣间”填写同一 HTTPS 根地址，可包含端口。
3. 点“连接试衣间”后 App 会记住地址，登录、商品图片和摄像头授权均使用所选站点。连接失败时可以点“更换地址”。

如果构建方希望固定服务，在 `mobile/service/origin.txt` 第一行写入自己的 HTTPS 根地址（UTF-8 文本），再重新构建。初始文件留空，对应首次打开时手动填写。

## 构建手机安装包

### 安卓

1. 用 Android Studio 打开 `mobile/android`，选 JDK 17，安装 Android SDK Platform 35 与 Build Tools 35.0.0。工程自带 Gradle 8.11.1 Wrapper。
2. 在该目录运行 `./gradlew.bat assembleDebug`（Windows PowerShell）或 `sh gradlew assembleDebug`（macOS/Linux）。
3. 调试包输出到 `app/build/outputs/apk/debug/app-debug.apk`。连接已开启 USB 调试的安卓手机后，也可在 Android Studio 点 Run 安装。最低系统版本为 Android 8.0；AR 另需支持 WebGL 和 WebAssembly 的新版系统 WebView。
4. 准备分发时，在 Android Studio 使用 Generate Signed Bundle / APK，设置自己的发布签名。

### iPhone / iPad

1. 在安装 Xcode 的 Mac 上安装 XcodeGen（Homebrew 命令为 `brew install xcodegen`）。
2. 在 `mobile/ios` 目录运行 `xcodegen generate`，然后打开生成的 `Rely.xcodeproj`。
3. 在 Rely target 的 Signing & Capabilities 中选择自己的 Team，按需调整 Bundle Identifier。连接运行 iOS 16 或更高版本的设备，在 Xcode 点 Run 安装调试。
4. 准备分发时，使用 Product → Archive，然后在 Organizer 中签名和导出。真实摄像头、遮挡与渲染帧率需要在物理设备上验收。

安卓客户端使用系统 WebView，iOS 客户端使用 WKWebView。系统图片选择器负责主图和补图，摄像头只请求视频权限。更新服务端页面后，两端会在重新打开时加载新版本。
