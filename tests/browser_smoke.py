"""Exercise the full UI against an isolated account database and a simulated camera.

Run with the project Python plus playwright and installed Chromium or Edge.
Set RELY_QA_OUTPUT to save the desktop and phone screenshots.
"""
from contextlib import closing
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import ProxyHandler, build_opener

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_CAMERA = """
  navigator.mediaDevices.getUserMedia = async () => {
    const frame = document.createElement('canvas');
    frame.width = 640; frame.height = 480;
    const ctx = frame.getContext('2d');
    const img = new Image();
    img.src = '/media/studio.webp';
    await img.decode();
    function paint() {
      ctx.fillStyle = '#777'; ctx.fillRect(0, 0, 640, 480);
      if (!window.hideTestFace) ctx.drawImage(img, 0, 0, 640, 480);
    }
    paint();
    const timer = setInterval(paint, 60);
    const stream = frame.captureStream(16);
    window.fixtureTrack = stream.getVideoTracks()[0];
    const stop = window.fixtureTrack.stop.bind(window.fixtureTrack);
    window.fixtureTrack.stop = () => { clearInterval(timer); stop(); };
    return stream;
  };
"""


def screenshot(page, name):
    dest = os.environ.get("RELY_QA_OUTPUT")
    if dest:
        Path(dest).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(dest) / (name + ".png")), full_page=True)


def stage(message):
    print("STAGE:", message, flush=True)


def run(origin):
    with sync_playwright() as pw:
        stage("launch browser")
        edge = Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe"
        browser = pw.chromium.launch(executable_path=str(edge) if edge.exists() else None,
                                     args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        stage("create page")
        page = browser.new_page(viewport={"width": 1440, "height": 960}, reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script(FIXTURE_CAMERA)
        stage("open studio")
        page.goto(origin)
        stage("studio loaded")
        expect(page.get_by_role("heading", level=1)).to_be_visible()
        stage("desktop layout")
        screenshot(page, "studio-desktop")
        page.get_by_role("button", name="服装", exact=True).click()
        expect(page.locator(".product-card:visible")).to_have_count(1)
        page.get_by_role("button", name="全部", exact=True).click()
        expect(page.locator(".product-card:visible")).to_have_count(3)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        stage("phone layout")
        screenshot(page, "studio-phone")
        stage("open signup")
        page.get_by_role("button", name="上传商品", exact=True).click()
        page.get_by_role("button", name="注册账号").click()
        page.get_by_label("邮箱", exact=True).fill("wearer@example.test")
        page.get_by_label("密码", exact=True).fill("Test-wardrobe-837")
        page.get_by_role("button", name="创建账号", exact=True).click()
        stage("account created")
        expect(page.locator("#image-link")).to_have_count(0)
        blank = {"name":"blank.png", "mimeType":"image/png", "buffer":blank_image()}
        page.get_by_label("商品主图").set_input_files(blank)
        page.get_by_role("button", name="识别商品").click()
        expect(page.locator("#notice")).to_have_text("❌未识别成功，换个商品试试吧")
        stage("failure notice")
        page.get_by_label("拍摄商品照片").set_input_files(ROOT / "web/media/glasses.webp")
        expect(page.locator("#main-name")).to_have_text("拍摄的商品图片")
        stage("camera upload input")
        page.evaluate("""async () => {
          const response = await fetch('/media/glasses.webp');
          const file = new File([await response.blob()], 'pasted.webp', {type: 'image/webp'});
          const transfer = new DataTransfer(); transfer.items.add(file);
          document.dispatchEvent(new ClipboardEvent('paste', {clipboardData: transfer, cancelable: true}));
        }""")
        expect(page.locator("#main-name")).to_have_text("剪贴板中的商品图片")
        stage("clipboard upload")
        page.get_by_label("商品主图").set_input_files(ROOT / "web/media/glasses.webp")
        page.get_by_label("细节照片").set_input_files(ROOT / "web/media/glasses.webp")
        page.get_by_role("button", name="识别商品").click()
        expect(page.get_by_role("heading", name="试穿眼镜")).to_be_visible(timeout=60000)
        expect(page.locator("#notice")).to_have_text("✔️识别成功，当前商品为＇眼镜＇")
        stage("successful recognition")
        page.get_by_role("button", name="打开摄像头", exact=True).click()
        expect(page.locator(".indicator")).to_have_attribute("data-state", "tracking", timeout=90000)
        stage("camera tracking")
        screenshot(page, "fitting-camera-fixture")
        with page.expect_download(timeout=30000) as photo_download:
            page.locator("#save-photo").click()
        assert Path(photo_download.value.path()).stat().st_size > 1000
        stage("photo saved")
        page.locator("#save-clip").click()
        page.wait_for_timeout(1600)
        with page.expect_download(timeout=30000) as clip_download:
            page.locator("#save-clip").click()
        assert Path(clip_download.value.path()).stat().st_size > 1000
        stage("clip saved")
        if page.evaluate("Boolean(window.documentPictureInPicture)"):
            page.locator("#float-view").click()
            expect(page.locator(".floating-placeholder")).to_be_visible(timeout=10000)
            page.evaluate("documentPictureInPicture.window.close()")
            expect(page.locator(".camera-stage")).to_be_visible()
        stage("picture in picture")
        page.evaluate("window.hideTestFace = true")
        expect(page.locator(".indicator")).to_have_attribute("data-state", "searching", timeout=15000)
        stage("tracking loss")
        page.get_by_role("button", name="关闭", exact=True).click()
        assert page.evaluate("window.fixtureTrack.readyState === 'ended'")
        stage("camera released")
        page.get_by_role("link", name="我的衣橱").click()
        expect(page.locator("#wardrobe .product-card")).to_have_count(1)
        page.reload()
        expect(page.locator("#wardrobe .product-card")).to_have_count(1)
        stage("wardrobe persisted after reload")
        page.get_by_role("button", name="我的账号").click()
        page.get_by_role("button", name="退出登录").click()
        expect(page.get_by_role("heading", name="登录查看衣橱")).to_be_visible()
        page.get_by_role("button", name="登录衣来").click()
        page.get_by_label("邮箱", exact=True).fill("wearer@example.test")
        page.get_by_label("密码", exact=True).fill("Test-wardrobe-837")
        page.locator("#auth-form button[type=submit]").click()
        expect(page.locator("#wardrobe .product-card")).to_have_count(1)
        stage("relogin wardrobe")
        assert not errors, errors
        stage("close browser")
        browser.close()


def blank_image():
    from io import BytesIO
    from PIL import Image
    data = BytesIO()
    Image.new("RGB", (120, 120), "white").save(data, "PNG")
    return data.getvalue()


if __name__ == "__main__":
    with TemporaryDirectory(prefix="rely-ui-") as data_dir:
        with closing(socket.socket()) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        origin = f"http://127.0.0.1:{port}"
        server = subprocess.Popen([sys.executable, "server.py", "--port", str(port)], cwd=ROOT,
                                  env={**os.environ, "RELY_DATA_DIR": data_dir}, stdout=subprocess.DEVNULL)
        try:
            client = build_opener(ProxyHandler({}))
            for _ in range(60):
                try:
                    with client.open(origin + "/api/session", timeout=1):
                        break
                except OSError:
                    if server.poll() is not None:
                        raise RuntimeError("Test server stopped before startup.")
                    time.sleep(.25)
            run(origin)
            print("PASS: upload recognition, AR try-on, photo and clip capture, wardrobe persistence and account isolation.")
        finally:
            server.terminate()
            server.wait(timeout=10)
