"""Drive each simulated camera from fresh HTTP responses of a loopback v1 service."""

import argparse
import hashlib
import http.client
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from service_latency import exchange

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model-backend"))
sys.path.insert(0, str(ROOT / "tests/integration"))
import framing_contract as contract
from training.composition.train import fetch_photo
from training.reframing.closed_loop import CameraRun, STARTS, aspect_for
from training.reframing.dataset import CACHE, selected_photos


def wait_ready(connection):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            response, body = exchange(connection)
            if (response.status, body) == (200, {"status": "ready"}):
                return
            if (response.status, body) != (503, {"code": "unavailable"}):
                raise RuntimeError(f"Unexpected /healthz status or body: {response.status}, {body}")
        except (ConnectionRefusedError, ConnectionResetError):
            connection.close()
        time.sleep(.25)
    raise TimeoutError("No ready service within 180 seconds")


class Phone:
    def __init__(self, connection):
        self.connection = connection
        self.next_request = 0.
        self.media = contract.response_media(contract.ANALYZE, 200)

    def observe(self, jpeg):
        pause = self.next_request - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        start = time.monotonic()
        # exchange sends one HTTP request with a fresh UUIDv4 and checks its echo.
        # HTTPConnection returns the first response without following redirects.
        response, body = exchange(self.connection, jpeg)
        end = time.monotonic()
        self.next_request = end + .51
        elapsed_ms = 1000 * (end - start)
        if response.status != 200 or elapsed_ms >= 2500:
            raise RuntimeError(f"HTTP {response.status} after {elapsed_ms:.1f} ms")
        if response.getheader("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            raise ValueError("Expected an application/json response")
        contract.validate_response(self.media, body)
        return body, elapsed_ms, response.status


def run_sequence(phone, photo, row, aspect, start, policy, model):
    camera = CameraRun(photo, aspect, start, policy)
    trace = []
    while not camera.done:
        jpeg = camera.jpeg()
        try:
            body, elapsed_ms, status = phone.observe(jpeg)
        except Exception as exc:
            raise RuntimeError(f"Failed request for {row['id']}/{start} {policy}, step {len(trace)}") from exc
        event = camera.observe(body)
        trace.append({**event, "response": body, "elapsed_ms": elapsed_ms,
                      "http_status": status, "jpeg_sha256": hashlib.sha256(jpeg).hexdigest()})
    return {
        "model": model, "contract_version": contract.SPEC["info"]["version"], "policy": policy,
        "photo": row["id"], "author": row["author"], "source": row["source"],
        "source_sha256": row["sha256"], "aspect": f"{aspect[0]}:{aspect[1]}", "start": start,
        "stop_reason": camera.stop_reason, "events": trace,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=("follow", "stay"), required=True)
    cli.add_argument("--base-url", default="http://127.0.0.1:8000")
    cli.add_argument("--output", type=Path, required=True, help="completed sequences, one per JSONL row")
    cli.add_argument("--shard-index", type=int, default=0, help="zero-based original-photo shard")
    cli.add_argument("--shard-count", type=int, default=1)
    cli.add_argument("--model-label", default="B04", help="label for the service configured at --base-url")
    args = cli.parse_args()
    base = urlsplit(args.base_url)
    if (base.scheme != "http" or base.hostname not in {"localhost", "127.0.0.1", "::1"}
            or base.path not in ("", "/") or base.query or base.fragment):
        cli.error("Use the root URL of a local DSW HTTP service")
    manifest = selected_photos("blind")
    if not 0 <= args.shard_index < args.shard_count <= len(manifest):
        cli.error("Require 0 <= shard-index < shard-count <= number of original photos")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    connection = http.client.HTTPConnection(base.hostname, base.port or 80, timeout=2.5)
    phone = Phone(connection)
    sequences = frames = 0
    try:
        with partial.open("w", encoding="utf-8") as stream:
            wait_ready(connection)
            CACHE.mkdir(parents=True, exist_ok=True)
            for i, row in enumerate(manifest):
                if i % args.shard_count != args.shard_index:
                    continue
                with fetch_photo(row, CACHE) as photo:
                    for start in STARTS:
                        result = run_sequence(phone, photo, row, aspect_for(i), start, args.arm, args.model_label)
                        print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
                        sequences += 1
                        frames += len(result["events"])
        partial.replace(args.output)
    finally:
        connection.close()
    print(f"{args.model_label} {args.arm}: {sequences} completed sequences, {frames} HTTP observations, {args.output}")


if __name__ == "__main__":
    main()
