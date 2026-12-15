"""Exercise local reference framing through the real camera and compare its MediaStore export.

Called by android_prephone.py on the freshly authorized acceptance app, in portrait,
with a static imagefile camera, the frozen local Scenario mock and both cloud switches off.
"""
import io
import json
import os
from pathlib import Path
import re
import subprocess
import time

from PIL import Image, ImageChops, ImageStat

from android_device import PACKAGE


def _work_ids(device):
    listing = subprocess.check_output([
        os.environ["ADBUTILS_ADB_PATH"], "-s", device.serial, "exec-out", "run-as", PACKAGE,
        "find", "files/works", "-maxdepth", "2", "-name", "work.json",
    ], text=True, encoding="utf8", timeout=10)
    return set(re.findall(r"^files/works/([0-9a-f-]{36})/work\.json$", listing, re.MULTILINE))


def _saved_png(device, work_id):
    # Read only the MediaStore URI recorded by this acceptance install for this shot.
    row = device.shell(f"run-as {PACKAGE} cat files/works/{work_id}/work.json")
    work = json.loads(row.output)
    uri = work["albumUri"]
    assert work["id"] == work_id and re.fullmatch(r"content://media/external_primary/images/media/[0-9]+", uri)
    data = subprocess.check_output([
        os.environ["ADBUTILS_ADB_PATH"], "-s", device.serial, "exec-out", "content", "read", "--uri", uri
    ], timeout=40)
    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "PNG", image.format
        return image.convert("RGB")


def _compare_exports(reference, ordinary, target):
    assert reference.size == ordinary.size, (reference.size, ordinary.size)
    width, height = reference.size
    x, y = target
    # The marker is much smaller than the frame. Test its neighborhood and the
    # hint band separately so a bright, burned-in circle cannot hide in a global mean.
    regions = {
        "whole": (0, 0, 1, 1),
        "marker": (max(0, x - .07), max(0, y - .07), min(1, x + .07), min(1, y + .07)),
        "hint": (0, 0, 1, .20),
    }
    results = {}
    for name, (left, top, right, bottom) in regions.items():
        rect = (int(width * left), int(height * top), int(width * right), int(height * bottom))
        diff = ImageChops.difference(reference.crop(rect), ordinary.crop(rect))
        mean = max(ImageStat.Stat(diff).mean)
        r, g, b = diff.split()
        hist = ImageChops.lighter(r, ImageChops.lighter(g, b)).histogram()
        changed = sum(hist[25:]) / sum(hist)
        results[name] = {"max_channel_mae": mean, "fraction_with_channel_error_over_24": changed}
        assert mean <= 1.5 and changed <= .001, (name, results)
    return results


def exercise_reference(device, mock, evidence_dir):
    folder = Path(evidence_dir)
    folder.mkdir(parents=True, exist_ok=True)
    aligned = "参考点已对齐"

    def tap(text):
        device(text=text).click(timeout=20)

    def see(text):
        assert device(text=text).wait(timeout=20), f"Missing {text}"

    def lock(points):
        # Skip sky or repeated textures that the app correctly declines to lock.
        for i, (x, y) in enumerate(points):
            area = device(description="点选参考位置")
            if not area.exists and i:
                tap("重选参照")
            assert area.wait(timeout=10), "Reference selection area is missing"
            # On entry allow a camera analysis frame to reach the local selector.
            time.sleep(.6)
            device.click(*area.center(offset=(x, y)))
            if device(text=aligned).wait(timeout=4):
                return (x, y)
        raise AssertionError("Could not lock any textured point in the fixed camera image")

    def save_shot():
        old = _work_ids(device)
        device(description="快门", enabled=True).click(timeout=20)
        assert device(description="编辑预览").wait(timeout=20)
        tap("保存")
        tap("高清 PNG")
        tap("保存到系统相册")
        see("继续拍摄")
        created = _work_ids(device) - old
        assert len(created) == 1, (old, _work_ids(device))
        photo = _saved_png(device, created.pop())
        tap("继续拍摄")
        return photo

    # Distinct landmarks in the licensed rocket imagefile used by this test: nose,
    # floodlight, mast junction and launch platform. The open sky is featureless.
    points = [(.90, .35), (.36, .885), (.50, .46), (.86, .88), (.14, .82)]
    events_at_start = len(mock.events)
    tap("参考帮拍")
    first = lock(points)
    tap("重选参照")
    second = lock([p for p in points if p != first])
    device.screenshot().save(folder / "reference-aligned.png")
    tap("取消帮拍")
    see("参考帮拍")
    assert len(mock.events) == events_at_start, "Offline reference mode sent a camera frame"

    mock.case = ("landscapeLeft", 0)
    tap("设置")
    device(description="云端推理开关").click(timeout=15)
    tap("拍摄")
    tap("AI 关")
    cloud_hint = device(text="← 向左一点")
    assert cloud_hint.wait(timeout=15)
    assert len(mock.events) > events_at_start
    tap("参考帮拍")
    assert device(description="点选参考位置").wait(timeout=10)
    stopped = len(mock.events)
    since = time.monotonic()
    assert cloud_hint.wait_gone(timeout=1), "Cloud direction remained visible in reference mode"
    lock([first])
    tap("重选参照")
    active_point = lock([second])
    time.sleep(max(0, 2.5 - (time.monotonic() - since)))
    assert len(mock.events) == stopped, "Mock received a frame while local reference was active"
    tap("取消帮拍")
    assert cloud_hint.wait(timeout=15)
    assert len(mock.events) > stopped
    assert mock.events[stopped][1] not in {event[1] for event in mock.events[:stopped]}

    tap("参考帮拍")
    active_point = lock([active_point])
    assert not cloud_hint.exists
    reference_png = save_shot()
    see("参考帮拍")
    assert cloud_hint.wait(timeout=15)
    tap("AI 开")
    ordinary_png = save_shot()
    assert device(description="快门", enabled=True).wait(timeout=20)
    tap("设置")
    device(description="云端推理开关").click(timeout=15)
    tap("拍摄")
    see("AI 关")

    metrics = _compare_exports(reference_png, ordinary_png, active_point)
    evidence = {"first_mark": first, "reselected_mark": second, "captured_mark": active_point,
                "size": reference_png.size, "pixel_difference": metrics, "quiet_window_seconds": 2.5}
    (folder / "reference.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"PASS reference lock, reselect, cancel, cloud suppression and recovery; PNG comparison {metrics}", flush=True)
    return evidence
