"""Compare the pre-phone UI against the A08 APK using the same image-backed camera."""
import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import time

from android_device import APK, PACKAGE, ROOT, test_install
from android_phase_one import Scenario, until
from android_reference import exercise_reference


@contextmanager
def display_profile(d):
    """Restore exactly the dedicated emulator's prior display overrides."""
    def override(setting):
        text = d.shell("wm " + setting).output
        return text.split("Override " + setting + ": ")[-1].strip() if "Override" in text else "reset"
    size, density = override("size"), override("density")
    scale = d.shell("settings get system font_scale").output.strip()
    rotation = d.shell("wm user-rotation").output.strip()
    try:
        d.shell("wm user-rotation lock 0")
        yield
    finally:
        d.shell("wm size " + size)
        d.shell("wm density " + density)
        d.shell("settings delete system font_scale" if scale == "null" else "settings put system font_scale " + scale)
        d.shell("wm user-rotation " + rotation)


class Profile:
    def __init__(self, device, folder, baseline):
        self.d = device
        self.folder = folder
        self.baseline = baseline
        self.steps = []
        folder.mkdir(parents=True, exist_ok=True)

    def tap(self, label, **selector):
        target = self.d(**(selector or {"text": label}))
        assert target.wait(timeout=15), f"Missing {label}"
        target.click()
        self.steps.append(label)

    def see(self, label):
        assert self.d(text=label).wait(timeout=20), f"Missing {label}"

    def photo(self, name):
        time.sleep(.45)
        self.d.screenshot().save(self.folder / (name + ".png"))

    def finish(self, flow):
        (self.folder / (flow + ".json")).write_text(json.dumps(self.steps, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"{flow}: {len(self.steps)} actions | " + " > ".join(self.steps), flush=True)
        self.steps.clear()

    def open(self):
        self.d.app_start(PACKAGE, activity="cn.framemate.MainActivity", wait=True)
        self.see("同意并继续")
        time.sleep(.9)
        self.tap("同意并继续")
        self.tap("同意上传")
        until(lambda: self.d(description="快门", enabled=True).exists, seconds=20)
        self.steps.clear()

    def capture(self):
        self.photo("camera")
        self.tap("快门", description="快门", enabled=True)
        assert self.d(description="编辑预览").wait(timeout=20)
        self.tap("一句话调色")
        self.tap("天空提蓝")
        self.see("删除图层")
        self.photo("layer")
        if self.baseline:
            self.tap("应用方案")
        self.tap("保存")
        self.tap("保存到系统相册")
        self.see("继续拍摄")
        self.finish("capture")
        self.tap("继续拍摄")
        self.steps.clear()

    def import_and_undo(self):
        if self.baseline:
            self.tap("作品")
            self.tap("＋ 导入照片")
        else:
            self.tap("导入照片")
        self.tap("选取刚导出的照片", resourceIdMatches=r".*:id/(icon_thumbnail|image_thumbnail|thumbnail)")
        assert self.d(description="编辑预览").wait(timeout=20)
        slider = self.d(description="曝光滑杆")
        assert slider.wait(timeout=10)
        x, y = slider.center(offset=(.76, .5))
        self.d.click(x, y)
        self.steps.append("调整曝光")
        self.tap("撤销")
        self.see("+0.0 EV")
        self.finish("import")
        self.d.press("back")
        if self.baseline:
            self.tap("拍摄")
        else:
            assert self.d(description="快门", enabled=True).wait(timeout=15)
            # Restore the actual camera-import draft after process death.
            self.d.app_stop(PACKAGE)
            self.d.app_start(PACKAGE, activity="cn.framemate.MainActivity", wait=True)
            self.tap("恢复草稿")
            assert self.d(description="编辑预览").wait(timeout=15)
            self.d.press("back")
            assert self.d(description="快门", enabled=True).wait(timeout=15)
            print("PASS camera import returns to camera after cold draft restore", flush=True)

    def edit_recovery(self):
        # Stay in the camera after cancelling a system picker opened from the camera.
        self.tap("导入照片")
        until(lambda: self.d.app_current()["package"] != PACKAGE)
        self.d.press("back")
        assert self.d(description="快门", enabled=True).wait(timeout=15)
        self.tap("快门", description="快门", enabled=True)
        assert self.d(description="编辑预览").wait(timeout=20)
        self.tap("一句话调色")
        self.tap("天空提蓝")
        self.tap("查看范围")
        assert self.d(description="天空范围").wait(timeout=15)
        self.photo("mask")
        self.tap("隐藏范围")
        self.tap("查看原片")
        assert self.d(description="原片").wait(timeout=10)
        self.tap("返回效果")
        slider = self.d(description="图层强度")
        self.d.click(*slider.center(offset=(.25,.5)))
        strength = self.d(textMatches=r"[0-9]+%").get_text(timeout=10)
        assert 0 < int(strength[:-1]) < 100, strength
        self.tap("撤销")
        self.see("100%")
        self.tap("重做")
        self.see(strength)
        self.tap("保存")
        self.tap("取消，继续编辑")
        self.see("删除图层")
        self.see(strength)
        self.tap("删除图层")
        self.tap("撤销")
        self.see(strength)
        self.tap("应用方案")
        self.tap("还原")
        self.tap("保留编辑")
        self.d.app_stop(PACKAGE)
        self.d.app_start(PACKAGE, activity="cn.framemate.MainActivity", wait=True)
        self.tap("恢复草稿")
        self.tap("一句话调色")
        self.see(strength)
        self.tap("应用方案")
        self.d.press("back")
        assert self.d(description="快门", enabled=True).wait(timeout=15)
        print(f"PASS picker cancel, original/mask, strength {strength}, undo/redo, cancelled export, delete/undo and draft", flush=True)

    def settings_round_trips(self, count):
        pid = self.d.shell(f"pidof {PACKAGE}").output.strip()
        assert pid
        for i in range(count):
            self.tap("设置")
            self.see("隐私与设置")
            self.tap("拍摄")
            until(lambda: self.d(description="快门", enabled=True).exists)
            assert self.d.shell(f"pidof {PACKAGE}").output.strip() == pid, f"Process restarted on return {i+1}"
        print(f"PASS {count} camera/settings round trips in PID {pid}", flush=True)

    def compact(self):
        self.d.shell("wm size 720x1280")
        self.d.shell("wm density 320")
        self.d.shell("settings put system font_scale 1.3")
        tool_widths = {}
        for orientation, name in ((0,"small-portrait"), (1,"small-landscape")):
            self.d.shell(f"wm user-rotation lock {orientation}")
            until(lambda: (self.d.window_size()[0] > self.d.window_size()[1]) == bool(orientation))
            assert self.d(description="快门", enabled=True).wait(timeout=15)
            self.photo(name)
            if not self.baseline:
                widths = {}
                for label in ("参考帮拍", "一句话调色"):
                    node = self.d(text=label)
                    assert node.wait(timeout=10), f"{name}: missing {label}"
                    bounds = node.info["visibleBounds"]
                    widths[label] = bounds["right"] - bounds["left"]
                tool_widths[name] = widths
                self.tap("一句话调色")
                self.tap("返回")
                self.tap("参考帮拍")
                assert self.d(description="点选参考位置").wait(timeout=10)
                self.tap("取消帮拍")
                self.settings_round_trips(3)
        if not self.baseline:
            portrait, landscape = tool_widths["small-portrait"], tool_widths["small-landscape"]
            for label in portrait:
                assert abs(landscape[label] - portrait[label]) <= 2, (label, tool_widths)
            print(f"PASS visible camera tool widths (px): {tool_widths}; 6 settings round trips", flush=True)
        self.tap("快门", description="快门", enabled=True)
        assert self.d(description="编辑预览").wait(timeout=20)
        if not self.baseline:
            self.tap("一句话调色")
            self.tap("天空提蓝")
            self.see("删除图层")
            self.photo("landscape-editor")
            self.tap("保存")
            self.tap("保存到系统相册")
            self.see("继续拍摄")
            self.photo("landscape-saved")
            self.tap("继续拍摄")
            assert self.d(description="快门", enabled=True).wait(timeout=20)
            print("PASS small screen and 1.3x fonts: landscape shutter, editor and export", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--apk", type=Path, default=APK)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--settings-cycles", type=int, metavar="N",
                        help="only exercise a fresh launch and N camera/settings round trips")
    args = parser.parse_args()
    if args.settings_cycles is not None and args.settings_cycles < 1:
        parser.error("--settings-cycles must be positive")
    name = "baseline" if args.baseline else "candidate"
    folder = ROOT / "build/prephone" / name
    mock_context = nullcontext(None) if args.baseline or args.settings_cycles else Scenario()
    with mock_context as mock, test_install(args.serial, args.apk, grant_runtime=True) as device, display_profile(device):
        p = Profile(device, folder, args.baseline)
        try:
            p.open()
            if args.settings_cycles:
                p.settings_round_trips(args.settings_cycles)
                return
            p.capture()
            p.import_and_undo()
            if not args.baseline:
                p.edit_recovery()
                exercise_reference(device, mock, folder)
            p.compact()
        except Exception:
            exits = device.shell(f"dumpsys activity exit-info {PACKAGE}").output
            (folder / "failure-exit-info.txt").write_text(exits, encoding="utf8")
            p.photo("failure")
            (folder / "failure.xml").write_text(device.dump_hierarchy(), encoding="utf8")
            raise


if __name__ == "__main__":
    main()
