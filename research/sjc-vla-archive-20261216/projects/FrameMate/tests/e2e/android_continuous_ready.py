"""Compare the real camera hint after eight consecutive 200 ms and 1300 ms responses."""
import argparse
import json
import time
from pathlib import Path
import xml.etree.ElementTree as ET

from android_device import APK, ROOT, test_install
from android_phase_one import contract, until
from android_ready_hint import READY, UP, StepServer, open_camera_ai


def measure(device, server, delay_ms):
    # Queue the whole group before the first hold. UI inspection never paces the server.
    examples = contract.SPEC["components"]["examples"]
    hold = examples["portraitReady"]["value"]
    reject = examples["noSubject"]["value"]
    offset = len(server.replies)
    server.step(reject, .5)
    for _ in range(8):
        server.step(hold, delay_ms / 1000)
    server.step(dict(hold, direction="up"), delay_ms / 1000)
    samples = []
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        label = UP if len(server.replies) >= offset + 10 else READY
        begin = time.monotonic()
        shown = bool(device(text=label).exists)
        samples.append((begin, time.monotonic(), label, shown))
        if len(server.replies) == offset + 10 and time.monotonic() - server.replies[-1][1] >= .6:
            break
        time.sleep(.01)
    replies = server.replies[offset:]
    assert len(replies) == 10 and len({row[2] for row in replies}) == 10, replies

    frames = []
    for index, (arrived, sent, _) in enumerate(replies[1:]):
        window_end = min(sent + .75, replies[index + 2][1]) if index < 8 else sent + .6
        label = UP if index == 8 else READY
        observations = [shown for begin, end, text, shown in samples
                        if text == label and begin >= sent + .075 and end < window_end]
        assert observations, f"No UI reading in the window for {delay_ms} ms, frame {index + 1}"
        frames.append({
            "frame": index + 1, "response": "up" if index == 8 else "hold",
            "handler_ms": round(1000 * (sent - arrived)),
            "samples": len(observations), "visible": sum(observations),
        })
    texts = {node.get("text") for node in ET.fromstring(device.dump_hierarchy()).iter("node")}
    assert UP in texts and READY not in texts, (delay_ms, sorted(texts))
    stable = [shown for begin, end, text, shown in samples
              if text == READY and begin >= replies[2][1] + .075 and end < replies[9][1]]
    gaps = [round(1000 * (b[1] - a[1])) for a, b in zip(replies[1:8], replies[2:9])]
    return {"delay_ms": delay_ms, "frames": frames, "response_gaps_ms": gaps,
            "confirmed_span_samples": len(stable), "confirmed_span_visible": sum(stable)}


def verify_resets(device, server):
    examples = contract.SPEC["components"]["examples"]
    hold = examples["portraitReady"]["value"]
    refused = "未找到明确主体"
    trace = []

    def confirm(label):
        assert server.step(hold, .2).wait(10), label
        time.sleep(.25)
        assert not device(text=READY).exists and not device(text=refused).exists, label
        assert server.step(hold, .2).wait(5) and device(text=READY).wait(timeout=1), label
        trace.append({"after": label, "first_hold_ready": False, "second_hold_ready": True})

    confirm("movement")
    assert server.step(examples["noSubject"]["value"]).wait(5)
    assert device(text=refused).wait(timeout=1) and not device(text=READY).exists
    confirm("no_guidance")

    def interrupt(action):
        # Make the old view's pending response identifiable before the interruption.
        until(lambda: len(server.arrivals) > len(server.replies), seconds=2)
        old_reply = server.step(hold, 1.2)
        action()
        until(lambda: not device(text=READY).exists, seconds=1)
        assert device(description="快门", enabled=True).exists
        assert old_reply.wait(3)
        time.sleep(.15)
        assert not device(text=READY).exists

    interrupt(lambda: device(text="4:3").click())
    assert device(text="1:1").exists
    confirm("view_change")
    assert device.shell("cmd connectivity airplane-mode").output.strip() == "disabled"
    try:
        interrupt(lambda: device.shell("cmd connectivity airplane-mode enable"))
    finally:
        device.shell("cmd connectivity airplane-mode disable")
    confirm("network_restored")
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--apk", type=Path, default=APK)
    parser.add_argument("--baseline", action="store_true", help="Record the pre-A16 comparison APK")
    args = parser.parse_args()
    groups = []
    with StepServer() as server, test_install(args.serial, args.apk, grant_runtime=True) as device:
        open_camera_ai(device)
        for delay in ((200, 1300) if args.baseline else (200, 1300, 1800)):
            groups.append(measure(device, server, delay))
        resets = [] if args.baseline else verify_resets(device, server)
    folder = ROOT / "build/a16"
    folder.mkdir(parents=True, exist_ok=True)
    name = "baseline" if args.baseline else "candidate"
    evidence = {"case": "portraitReady", "groups": groups, "recovery": resets}
    (folder / (name + ".json")).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")
    for group in groups:
        first, *confirmations, turn = group["frames"]
        count = sum(f["visible"] == f["samples"] for f in confirmations)
        print(f"{group['delay_ms']} ms: first ready {first['visible']}/{first['samples']}, "
              f"confirmed {count}/7, first up {turn['visible']}/{turn['samples']}")
        assert first["visible"] == 0 and turn["visible"] == turn["samples"]
        if not args.baseline or group["delay_ms"] == 200:
            assert count == 7, group
            if group["delay_ms"] in (200, 1300):
                assert group["confirmed_span_visible"] == group["confirmed_span_samples"], group


if __name__ == "__main__":
    main()
