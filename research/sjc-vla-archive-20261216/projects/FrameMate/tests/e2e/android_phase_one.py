"""Exercise the actual APK and frozen mock on a dedicated Android emulator.

Build with gradlew -PacceptanceApp :app:assembleDebug first. Install the packages
in requirements.txt and run python tests/e2e/android_phase_one.py --serial emulator-5554.
"""
import argparse
import asyncio
import io
import sys
import threading
import time
import uuid

from aiohttp import web
from PIL import Image

from android_device import PACKAGE, ROOT, test_install
sys.path.insert(0, str(ROOT / "tests/integration"))
import framing_contract as contract

class Scenario:
    """Select first-package mock behavior on the host. Record IDs and timing only."""
    def __init__(self):
        self.case = ("landscapeLeft", 0)
        self.events = []
        self.disconnects = []
        self.oversize_edges = []
        self.loop = asyncio.new_event_loop()
        self.server = None

    async def analyze(self, request):
        case, delay = self.case
        self.events.append((time.monotonic(), request.headers.get("X-Frame-Id"), case, delay))
        if case in {"400", "413", "415"}:
            data = await request.read()
            assert contract.jpeg_error(data) is None
            if case == "413":
                with Image.open(io.BytesIO(data)) as frame:
                    self.oversize_edges.append(max(frame.size))
            media = contract.response_media(contract.ANALYZE, int(case))
            body = media["examples"]["invalidJpeg"]["value"] if case == "400" else media["example"]
            return web.json_response(body, status=int(case))
        handler = next(route.handler for route in contract.mock_app(case, delay).router.routes() if route.method == "POST")
        if not delay:
            return await handler(request)
        started = time.monotonic()
        connection = request.transport
        response = asyncio.create_task(handler(request))
        while not response.done():
            if connection is not None and connection.is_closing():
                self.disconnects.append(time.monotonic() - started)
                break
            await asyncio.sleep(.02)
        return await response

    async def start(self):
        app = web.Application()
        app.router.add_post(contract.ANALYZE, self.analyze)
        self.server = web.AppRunner(app, access_log=None)
        await self.server.setup()
        await web.TCPSite(self.server, "127.0.0.1", 8000).start()

    def __enter__(self):
        self.loop.run_until_complete(self.start())
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        asyncio.run_coroutine_threadsafe(self.server.cleanup(), self.loop).result(12)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()


def until(predicate, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.1)
    raise AssertionError("Timed out waiting for " + str(predicate))


def exercise(device, mock):
    def click(label):
        node = device(text=label)
        assert node.wait(timeout=15), f"Missing {label}"
        node.click()

    def see(label):
        assert device(textContains=label).wait(timeout=15), f"Missing {label}"

    def stable(seconds=1.2):
        count = len(mock.events)
        time.sleep(seconds)
        assert len(mock.events) == count, "Received frame while gate closed"

    def launch():
        device.app_start(PACKAGE, activity="cn.framemate.MainActivity", wait=True)
        # A relaunch can expose Compose nodes before the window transition accepts touches.
        device.wait_activity("cn.framemate.MainActivity", timeout=8)
        time.sleep(.9)

    def allow(deny=False):
        button_id = "permission_deny_button" if deny else "permission_allow_foreground_only_button"
        button = device(resourceId="com.android.permissioncontroller:id/" + button_id)
        assert button.wait(timeout=12)
        # Android briefly filters touches immediately after each permission dialog appears.
        time.sleep(1)
        button.click()

    def shutter():
        device(description="快门", enabled=True).click(timeout=20)

    launcher = device.shell("cmd package resolve-activity --brief -a android.intent.action.MAIN -c android.intent.category.HOME").output.strip().splitlines()[-1].split("/")[0]
    launch()
    see("隐私政策与用户协议")
    click("不同意并退出")
    until(lambda: device.app_current()["package"] == launcher)
    launch()
    click("同意并继续")
    message = device(resourceId="com.android.permissioncontroller:id/permission_message")
    assert message.wait(timeout=15)
    camera_question = message.get_text()
    allow()
    until(lambda: message.exists and message.get_text() != camera_question)
    allow(deny=True)
    until(lambda: device.app_current()["package"] == launcher)
    launch()
    click("同意并继续")
    assert message.wait(timeout=15) and message.get_text() != camera_question
    allow()
    see("取景帧上传授权")
    stable()
    click("拒绝并退出")
    until(lambda: device.app_current()["package"] == launcher)
    launch()
    click("同意并继续")
    click("同意上传")
    see("AI 关")
    click("AI 关")
    stable()
    assert not mock.events
    print("PASS agreement refusal, runtime queue, upload refusal, cloud-off zero frames", flush=True)

    click("作品")
    see("示例作品 · 非你的相册")
    click("蓝调时刻")
    see("示例预览")
    assert not device(text="保存").exists
    click("一句话调色")
    click("天空提蓝")
    see("删除图层")
    click("应用方案")
    device.press("back")
    click("拍摄")
    click("风格")
    click("胶片低饱和")
    see("ISO")
    click("应用方案，继续拍摄")
    shutter()
    see("保存")
    click("一句话调色")
    click("整体更暖")
    see("删除图层")
    click("应用方案")
    click("撤销")
    click("重做")
    click("保存")
    click("保存到系统相册")
    click("查看我的作品")
    see("个人作品 · 1")
    click("＋ 导入照片")
    until(lambda: device.app_current()["package"] != PACKAGE)
    device.press("back")
    see("我的作品")
    click("＋ 导入照片")
    picker_item = device(resourceIdMatches=r".*:id/(icon_thumbnail|image_thumbnail|thumbnail)")
    assert picker_item.wait(timeout=12), "System photo picker has no image"
    picker_item[0].click()
    see("编辑作品")
    device.app_stop(PACKAGE)
    launch()
    click("恢复草稿")
    see("编辑作品")
    device.press("back")
    see("我的作品")
    device(descriptionStartsWith="管理").click()
    click("重命名")
    device(className="android.widget.EditText").set_text("A08")
    click("确定")
    click("A08")
    see("保存")
    click("一句话调色")
    see("删除图层")
    click("应用方案")
    device.press("back")
    see("我的作品")
    click("拍摄")
    click("设置")
    device(description="云端推理开关").click()
    click("拍摄")

    for case, hint in [("landscapeLeft","向左一点"),("portraitReady","可以拍摄"),("nightUp","抬高一点"),
                       ("macroRight","向右一点"),("landscapeDown","压低一点"),("lowLight","光线不足"),("noSubject","未找到明确主体")]:
        mock.case = (case, 0)
        see(hint)
    mock.case = ("lowConfidence", 0)
    until(lambda: not device(textContains="未找到明确主体").exists)
    print("PASS capture, export, rename, reopen; eight frozen response samples", flush=True)

    for fault in ("400", "413", "415", "500", "503", "504"):
        mock.case = ("portraitReady", 0)
        see("可以拍摄")
        mock.case = (fault, 0)
        until(lambda: any(e[2] == fault for e in mock.events))
        until(lambda: not device(text="可以拍摄").exists)
        if fault == "413":
            until(lambda: len(mock.oversize_edges) >= 2)
            assert mock.oversize_edges[1] < mock.oversize_edges[0], mock.oversize_edges
    print(f"PASS 400/413/415/500/503/504 degrade and recover. JPEG edges after 413: {mock.oversize_edges[:2]}", flush=True)
    mock.case = ("429", 0)
    until(lambda: any(e[2]=="429" for e in mock.events))
    rejected = next(e for e in mock.events if e[2]=="429")
    mock.case = ("landscapeLeft", 0)
    see("向左一点")
    following = mock.events[mock.events.index(rejected)+1]
    gap = following[0]-rejected[0]
    assert gap >= 2 and rejected[1] != following[1], (rejected, following)
    print(f"PASS 429 waited {gap:.3f}s and resumed with fresh UUID", flush=True)

    mock.case = ("portraitReady", 3000)
    until(lambda: any(e[3]==3000 for e in mock.events))
    until(lambda: not device(textContains="向左一点").exists, 3.2)
    assert not device(text="可以拍摄").exists
    time.sleep(1)
    assert not device(text="可以拍摄").exists
    until(lambda: bool(mock.disconnects), 4)
    assert mock.disconnects[0] < 2.7, mock.disconnects
    print(f"PASS 3000 ms response: client closed socket after {mock.disconnects[0]:.3f}s", flush=True)
    shutter()
    see("保存")
    stable()
    device.press("back")
    mock.case = ("nightUp", 0)
    see("抬高一点")
    rotation = device.shell("wm user-rotation").output.strip()
    original_size = device.window_size()
    try:
        device.shell("wm user-rotation lock 1")
        until(lambda: device.window_size()[0] > device.window_size()[1])
        see("抬高一点")
    finally:
        device.shell("wm user-rotation " + rotation)
    # Rotation is asynchronous. Let the restored view bind its camera and display
    # a fresh result before using coordinates from its accessibility tree.
    until(lambda: device.window_size() == original_size)
    mock.case = ("macroRight", 0)
    see("向右一点")
    click("4:3")
    see("1:1")
    mock.case = ("nightUp", 0)
    see("抬高一点")
    # Drop the actual default network while a valid guide is visible.
    airplane = device.shell("cmd connectivity airplane-mode").output.strip()
    assert airplane == "disabled", airplane
    try:
        device.shell("cmd connectivity airplane-mode enable")
        until(lambda: not device(textContains="抬高一点").exists, 3)
        stable()
    finally:
        device.shell("cmd connectivity airplane-mode disable")
    see("抬高一点")
    click("AI 开")
    stable(2.6)
    click("AI 关")
    see("抬高一点")
    click("设置")
    device(description="云端推理开关").click()
    click("拍摄")
    stable(2.6)
    ids = [e[1] for e in mock.events]
    assert len(set(ids)) == len(ids) and all(str(uuid.UUID(i, version=4))==i for i in ids)
    print(f"PASS late replies discarded, shutter available, new view recovers; {len(ids)} distinct camera frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    args = parser.parse_args()
    with Scenario() as mock, test_install(args.serial) as device:
        try:
            exercise(device, mock)
        except Exception:
            output = ROOT / "build/a08-failure.xml"
            output.parent.mkdir(exist_ok=True)
            output.write_text(device.dump_hierarchy(), encoding="utf8")
            print(f"Failure UI: {output}", file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
