"""Measure the frozen 1B holdout via the scene branch or the actual HTTP service."""

import argparse
import asyncio
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout
from jsonschema import ValidationError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tests/integration"))
import framing_contract as contract


def frames(cases):
    for case in cases:
        jpeg = (HERE / "frames" / (case["id"] + ".jpg")).read_bytes()
        if hashlib.sha256(jpeg).hexdigest() != case["sha256"] or contract.jpeg_error(jpeg):
            raise ValueError(f"Invalid holdout frame: {case['id']}")
        yield case, jpeg


def assess(case, prediction, scene_only):
    if "reason" in case:
        return {
            "false_accept": "scene" in prediction,
            "correct_reason": prediction.get("reason") == case["reason"],
        }
    scene_hit = prediction.get("scene") == case["scene"]
    score = {"scene_correct": scene_hit}
    if scene_only:
        return score

    score.update(direction_correct=False, box_correct=False, composition_correct=False, joint_correct=False)
    if prediction.get("status") != "ok":
        return score
    box = prediction["box"]
    left, top, right, bottom = (box[k] for k in ("left", "top", "right", "bottom"))
    x0, y0, x1, y1 = case["roi"]
    kept_x = max(0, min(x1, right) - max(x0, left))
    kept_y = max(0, min(y1, bottom) - max(y0, top))
    coverage = (kept_x * kept_y) / ((x1 - x0) * (y1 - y0))
    area = (right - left) * (bottom - top)
    extends = case.get("extend")
    reaches = (extends != "up" or top <= -0.02) and (extends != "left" or left <= -0.02)
    box_hit = coverage >= 0.90 and 0.20 <= area <= 2.25 and reaches
    direction_hit = prediction["direction"] in case["directions"]
    composition_hit = box_hit and direction_hit
    score.update(
        roi_coverage=round(coverage, 4),
        box_area=round(area, 4),
        direction_correct=direction_hit,
        box_correct=box_hit,
        composition_correct=composition_hit,
        joint_correct=composition_hit and scene_hit,
    )
    return score


async def service_rows(cases, base):
    rows = []
    async with ClientSession(timeout=ClientTimeout(total=2.5)) as client:
        for i, (case, jpeg) in enumerate(frames(cases)):
            if i:
                await asyncio.sleep(0.51)
            frame_id = str(uuid.uuid4())
            row = {"id": case["id"]}
            started = time.perf_counter()
            try:
                async with client.post(
                    base.rstrip("/") + contract.ANALYZE,
                    headers={"X-Frame-Id": frame_id, "Content-Type": "image/jpeg"},
                    data=jpeg,
                    allow_redirects=False,
                ) as response:
                    row["http"] = response.status
                    body = await response.json()
                    row["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
                    if response.status != 200:
                        raise ValueError(f"HTTP {response.status}: {body}")
                    contract.validate_response(contract.response_media(contract.ANALYZE, 200), body, frame_id)
                    row["prediction"] = {key: value for key, value in body.items() if key != "frame_id"}
                    row.update(assess(case, body, scene_only=False))
            except (ClientError, TimeoutError, ValueError, ValidationError) as error:
                row["error"] = str(error) or type(error).__name__
            rows.append(row)
    return rows


def scene_rows(cases):
    import cv2
    import numpy as np

    sys.path.insert(0, str(ROOT / "model-backend"))
    from framing.scene import SceneModel

    model = SceneModel()
    rows = []
    for case, jpeg in frames(cases):
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prediction = model(rgb)
        rows.append({"id": case["id"], "prediction": prediction, **assess(case, prediction, scene_only=True)})
    return rows


def ratio(rows, column):
    return {"count": sum(bool(row.get(column)) for row in rows), "total": len(rows)}


def summarize(cases, rows, scene_only):
    labels = {case["id"]: case for case in cases}
    positives = [row for row in rows if "scene" in labels[row["id"]]]
    negatives = [row for row in rows if "reason" in labels[row["id"]]]
    scenes = {}
    for scene in sorted({labels[row["id"]]["scene"] for row in positives}):
        subset = [row for row in positives if labels[row["id"]]["scene"] == scene]
        scenes[scene] = {"scene_correct": ratio(subset, "scene_correct")}
        if not scene_only:
            scenes[scene]["joint_correct"] = ratio(subset, "joint_correct")
    reasons = {}
    for reason in sorted({labels[row["id"]]["reason"] for row in negatives}):
        subset = [row for row in negatives if labels[row["id"]]["reason"] == reason]
        reasons[reason] = {"correct_reason": ratio(subset, "correct_reason"), "false_accept": ratio(subset, "false_accept")}
    result = {
        "scene_correct": ratio(positives, "scene_correct"),
        "correct_reason": ratio(negatives, "correct_reason"),
        "false_accept": ratio(negatives, "false_accept"),
        "scenes": scenes,
        "reasons": reasons,
        "invalid_exchanges": sum("error" in row for row in rows),
    }
    if not scene_only:
        result["composition_correct"] = ratio(positives, "composition_correct")
        result["joint_correct"] = ratio(positives, "joint_correct")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--scene-only", action="store_true", help="Call the real scene branch directly on the same decoded frames")
    modes.add_argument("--base-url", default="http://127.0.0.1:8000", help="Base URL of a ready service")
    parser.add_argument("--output", type=Path, help="Save all labels, predictions, scores and denominators as JSON")
    args = parser.parse_args()
    manifest = (HERE / "cases.json").read_bytes()
    cases = json.loads(manifest)
    rows = scene_rows(cases) if args.scene_only else asyncio.run(service_rows(cases, args.base_url))
    summary = summarize(cases, rows, args.scene_only)
    report = {
        "mode": "scene_only" if args.scene_only else "http",
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "summary": summary,
        "rows": [{**case, **row} for case, row in zip(cases, rows, strict=True)],
    }
    data = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(data + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
    else:
        print(data)
    return int(summary["invalid_exchanges"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
