"""Replay A15 on the real camera page. Use a fresh acceptance APK and a dedicated emulator."""
import argparse
import asyncio
import gzip
import json
import threading
import time
import xml.etree.ElementTree as ET

from aiohttp import web

from android_device import PACKAGE, ROOT, test_install
from android_phase_one import Scenario, until

READY = "可以拍摄"
UP = "↑ 抬高一点"
HINTS = {READY, UP, "↓ 压低一点", "← 向左一点", "向右一点 →", "光线不足", "未找到明确主体"}


class StepServer(Scenario):
    """Hold the next response until the previous frame's UI has been inspected."""
    def __init__(self):
        super().__init__()
        self.steps = asyncio.Queue()
        self.arrivals = []
        self.replies = []

    async def analyze(self, request):
        await request.read()
        arrived = time.monotonic()
        self.arrivals.append(arrived)
        try:
            reply, delay, sent = await asyncio.wait_for(self.steps.get(), timeout=5)
        except asyncio.TimeoutError:
            return web.Response(status=503)
        await asyncio.sleep(delay)
        response = web.json_response(dict(reply, frame_id=request.headers["X-Frame-Id"]))
        self.replies.append((arrived, time.monotonic(), request.headers["X-Frame-Id"]))
        sent.set()
        return response

    def step(self, reply, delay=0):
        sent = threading.Event()
        self.loop.call_soon_threadsafe(self.steps.put_nowait, (reply, delay, sent))
        return sent


def open_camera_ai(device):
    device.app_start(PACKAGE, activity="cn.framemate.MainActivity", wait=True)
    device(text="同意并继续").wait(timeout=12)
    time.sleep(.9)
    device(text="同意并继续").click()
    device(text="同意上传").click()
    device(text="设置").click(timeout=20)
    device(description="云端推理开关").click()
    device(text="拍摄").click()
    device(text="AI 关").click()


def verify(device, server, folder):
    with gzip.open(ROOT / "agents-log/evidence/011/trajectories.jsonl.gz", "rt") as archive:
        segment = next(row for row in map(json.loads, archive) if row["id"] == "361c18bd16ea0a78"
                       and row["model"] == "B10" and row["split"] == "blind2" and row.get("start") == "jitter")
    holds = [event["response"] for event in segment["events"]]
    no_subject = {"status": "no_guidance", "reason": "no_subject"}
    trace = []

    def inspect(label, expected, screenshot=False):
        nodes = ET.fromstring(device.dump_hierarchy()).iter("node")
        texts = {n.get("text") for n in nodes}
        hints = sorted(texts & HINTS)
        assert hints == ([expected] if expected else []), (label, hints, expected)
        assert device(description="快门", enabled=True).exists, label
        trace.append({"step": label, "hints": hints, "shutter_enabled": True})
        if screenshot:
            device.screenshot().save(folder / (label + ".png"))

    def show(label, reply, expected, screenshot=False, delay=0):
        # The next request can only start after the previous HTTP call finished.
        before = len(server.arrivals)
        assert server.step(reply, delay).wait(5), label
        until(lambda: len(server.arrivals) > before, seconds=2)
        inspect(label, expected, screenshot)
        return server.arrivals[before - 1]

    open_camera_ai(device)
    until(lambda: bool(server.arrivals))

    for i, reply in enumerate(holds, 1):
        show(f"jitter-{i}", reply, READY if i >= 2 else None, i == 3)
    show("first-move", dict(holds[-1], direction="up"), UP, True)
    show("no-subject", no_subject, "未找到明确主体")
    show("fresh-first", holds[0], None)
    # A slow but still valid frame must not get a fresh lifetime at delivery.
    last_good_request = show("fresh-second", holds[1], READY, delay=1.0)

    # Keep network connectivity, but let a directional response arrive too late.
    late = server.step(dict(holds[1], direction="up"), delay=3.2)
    until(lambda: not device(text=READY).exists, seconds=3)
    elapsed = round(1000 * (time.monotonic() - last_good_request))
    assert elapsed < 3000, elapsed
    trace.append({"step": "silent-timeout", "withdrawn_ms_after_server_received_last_good_frame": elapsed})
    assert late.wait(4)
    inspect("late-move", None, True)
    device(description="快门", enabled=True).click()
    assert device(description="编辑预览").wait(timeout=15)
    trace.append({"step": "shutter", "page": "编辑预览"})
    (folder / "ui.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print("PASS", segment["id"], trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    args = parser.parse_args()
    folder = ROOT / "build/a15/ui"
    folder.mkdir(parents=True, exist_ok=True)
    with StepServer() as server, test_install(args.serial, grant_runtime=True) as device:
        verify(device, server, folder)
