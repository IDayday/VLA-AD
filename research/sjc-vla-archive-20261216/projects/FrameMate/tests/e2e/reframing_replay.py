"""Compare the real loopback v1 service with frozen predictions on every sequence frame."""

import argparse
from collections import Counter
import hashlib
import http.client
import json
import math
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from service_latency import exchange, summary

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model-backend"))
sys.path.insert(0, str(ROOT / "tests/integration"))
import framing_contract as contract
from framing.composition import box_guidance
from framing.ranking import select_index
from training.reframing.dataset import iter_frames


def expected_response(row, selector, weights):
    scene = row["scene_result"]
    if "reason" in scene:
        return {"status": "no_guidance", **scene}
    proposals = row["proposals"]
    index = select_index(proposals, selector, weights)
    if index is None:
        return {"status": "no_guidance", "reason": "low_confidence"}
    return {"status": "ok", **scene, **box_guidance(proposals[index][0])}


def matches(body, expected):
    for key, value in expected.items():
        if key == "box":
            if any(not math.isclose(body[key][axis], edge, abs_tol=2e-4)
                   for axis, edge in value.items()):
                return False
        elif body.get(key) != value:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--rows", required=True, type=Path, help="JSONL captured by extract.py")
    parser.add_argument("--split", choices=("dev", "blind"), default="blind")
    parser.add_argument("--selector", choices=("baseline", "simple", "learned"), required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("Use a local DSW service")
    if (args.weights is not None) != (args.selector == "learned"):
        parser.error("Supply --weights for the learned selector only")
    weights = json.loads(args.weights.read_bytes()) if args.weights else None

    connection = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=2.5)
    outcomes = Counter()
    durations = []
    failures = []
    response_schema = contract.response_media(contract.ANALYZE, 200)
    try:
        with args.rows.open() as rows:
            for line, (meta, _, jpeg) in zip(rows, iter_frames(args.split), strict=True):
                row = json.loads(line)
                if (row["jpeg_sha256"] != hashlib.sha256(jpeg).hexdigest()
                        or (row["sequence"], row["step"]) != (meta["sequence"], meta["step"])):
                    raise ValueError("Replay frame identity differs from offline capture")
                # Start a fresh request after the preceding slot's rate-limit window.
                if durations:
                    time.sleep(.51)
                start = time.perf_counter()
                response, body = exchange(connection, jpeg)
                elapsed = (time.perf_counter() - start) * 1000
                if response.status != 200 or elapsed >= 2500:
                    raise RuntimeError(f"{meta['sequence']}/{meta['step']}: HTTP {response.status}, {elapsed:.1f} ms")
                contract.validate_response(response_schema, body)
                durations.append(elapsed)
                outcomes[body.get("reason", body["status"])] += 1
                if not matches(body, expected_response(row, args.selector, weights)):
                    failures.append([meta["sequence"], meta["step"]])
    finally:
        connection.close()
    report = {"selector": args.selector, "split": args.split, "outcomes": outcomes,
              "latency": summary(durations), "mismatches": failures}
    encoded = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n")
    print(encoded)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
