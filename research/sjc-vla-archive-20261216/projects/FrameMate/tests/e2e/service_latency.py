"""Time the first ready request, steady requests, and overload recovery on loopback."""

import argparse
import http.client
import io
import json
import math
import statistics
import time
import uuid
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageOps


def jpeg_crops(path):
    crops = []
    with Image.open(path) as photo:
        rgb = ImageOps.exif_transpose(photo).convert("RGB")
        for size in ((960, 720), (720, 960), (960, 960)):
            output = io.BytesIO()
            ImageOps.fit(rgb, size).save(output, format="JPEG", quality=85)
            frame = output.getvalue()
            if len(frame) > 524288:
                raise ValueError("Benchmark frame exceeds the contract byte limit")
            crops.append(frame)
    return crops


def exchange(connection, frame=None):
    if frame is None:
        connection.request("GET", "/healthz")
    else:
        frame_id = str(uuid.uuid4())
        connection.request("POST", "/v1/framing/analyze", frame, {
            "Content-Type": "image/jpeg", "X-Frame-Id": frame_id
        })
    response = connection.getresponse()
    body = json.loads(response.read())
    if frame is not None and response.status == 200 and body["frame_id"] != frame_id:
        raise ValueError("Frame ID mismatch")
    return response, body


def timed_request(connection, frame):
    start = time.perf_counter()
    response, body = exchange(connection, frame)
    millis = (time.perf_counter() - start) * 1000
    if response.status != 200 or millis >= 2500:
        raise RuntimeError(f"Expected HTTP 200 in <2500 ms, got {response.status} in {millis:.1f} ms")
    if body.get("status") != "ok":
        raise RuntimeError(f"Timing both model branches requires guidance, got {body}")
    return millis, body["status"]


def summary(values):
    return {
        "n": len(values),
        "p50_ms": round(statistics.median(values), 1),
        "p95_ms": round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 1),
        "max_ms": round(max(values), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--image", required=True, type=Path, help="Evaluation photograph with an identifiable scene")
    args = parser.parse_args()
    base = urlsplit(args.base_url)
    if base.scheme != "http" or base.hostname not in ("localhost", "127.0.0.1", "::1"):
        parser.error("Use a loopback HTTP service for the DSW benchmark")
    crops = jpeg_crops(args.image)
    connection = http.client.HTTPConnection(base.hostname, base.port or 80, timeout=4)
    try:
        deadline = time.monotonic() + 180
        while True:
            try:
                response, body = exchange(connection)
                if (response.status, body) == (200, {"status": "ready"}):
                    break
                if (response.status, body) != (503, {"code": "unavailable"}):
                    raise RuntimeError(f"Unexpected health response {response.status} {body}")
            except (ConnectionRefusedError, ConnectionResetError):
                connection.close()
            if time.monotonic() >= deadline:
                raise TimeoutError("Models did not become ready within 180 seconds")
            time.sleep(0.2)
        first_ms, first_status = timed_request(connection, crops[0])
        results = {}
        for ratio, frame in zip(("4:3", "3:4", "1:1"), crops, strict=True):
            times = []
            statuses = Counter()
            for _ in range(8):
                time.sleep(0.51)
                elapsed, status = timed_request(connection, frame)
                times.append(elapsed)
                statuses[status] += 1
            results[ratio] = {**summary(times), "responses": dict(statuses)}
        response, body = exchange(connection, crops[-1])
        if response.status != 429 or body != {"code": "rate_limited"}:
            raise RuntimeError(f"Burst request returned {response.status} {body}")
        retry = response.getheader("Retry-After", "")
        if not retry.isascii() or not retry.isdigit() or int(retry) < 1:
            raise ValueError("Expected positive Retry-After seconds")
        time.sleep(int(retry))
        recovery_ms, recovery_status = timed_request(connection, crops[-1])
        print(json.dumps({
            "first_ready_ms": round(first_ms, 1), "first_status": first_status,
            "steady": results, "rate_limited_http": 429, "retry_after_s": int(retry),
            "recovery_ms": round(recovery_ms, 1), "recovery_status": recovery_status,
        }, indent=2))
    finally:
        connection.close()


if __name__ == "__main__":
    main()
