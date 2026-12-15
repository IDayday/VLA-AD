"""Build locked NAVTEST geometry from the frozen manifest and score-free predictions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
from time import monotonic, sleep

import numpy as np

from risk_geometry import (
    DEFAULT_TIMES, FEATURE_NAMES, OUTPUT, RASTER_ROOT, SCHEMA_VERSION, TASK,
    _save_json, _save_npz, _sha, prepare_scene, risk_features,
)

MANIFEST = TASK / "inputs/qwen-navtest-lockbox.json"
PREDICTIONS = TASK / "results/qwen-navtest-lockbox/predictions"
BRANCHES = ("il_greedy", "rl_greedy", "rl_sampled")
SEEDS_PER_BRANCH = 32
CASES = 128


def _case_risk(case, path, manifest_sha, map_root):
    raw = path.read_bytes()
    receipt = json.loads(raw)
    q = case["query"]
    token = q["token"]
    observed = receipt["observation"]
    expected = {
        "raw_path": q["raw_path"],
        "current_frame_index": q["frame_index"],
        "history_frame_tokens": case["history_frame_tokens"],
        "published_timestamps_us": case["history_timestamps_us"],
    }
    if (receipt["manifest_sha256"] != manifest_sha
            or receipt["case"]["query"]["token"] != token
            or receipt["case"]["index"] != case["index"]
            or any(observed[key] != value for key, value in expected.items())):
        raise ValueError(f"Prediction binding mismatch for {token}")
    branches = receipt["branches"]
    if tuple(part["name"] for part in branches) != BRANCHES:
        raise ValueError(f"Branch order mismatch for {token}")
    plan = np.empty((len(BRANCHES), SEEDS_PER_BRANCH, len(DEFAULT_TIMES), 3), np.float32)
    branch_noise_hashes = []
    for b, branch in enumerate(branches):
        expected_head = BRANCHES[b].split("_", 1)[0]
        actions = branch["actions"]
        if len(actions) != SEEDS_PER_BRANCH:
            raise ValueError(f"Incomplete prediction branch for {token}, {BRANCHES[b]}")
        noise_hashes = []
        for i, (action, seed) in enumerate(zip(actions, case["action_seeds"], strict=True)):
            if (action["candidate_index"], action["action_seed"], action["head"]) != (i, seed, expected_head):
                raise ValueError(f"Candidate axis mismatch for {token}, {BRANCHES[b]}, {i}")
            native = np.asarray(action["native_trajectory"], dtype=np.float64)
            submitted = np.asarray(action["submitted_trajectory"], dtype=np.float64)
            if native.shape != (50, 3) or not np.isfinite(native).all() or not np.array_equal(native[4:40:5], submitted):
                raise ValueError(f"Invalid submitted trajectory for {token}, {BRANCHES[b]}, {i}")
            noise_hashes.append(action["expert_noise_sha256"])
            plan[b, i] = submitted
        branch_noise_hashes.append(noise_hashes)
    if (len(set(branch_noise_hashes[0])) != SEEDS_PER_BRANCH
            or any(v != branch_noise_hashes[0] for v in branch_noise_hashes[1:])):
        raise ValueError(f"Action identity mismatch across branches for {token}")

    frame_index = q["frame_index"]
    if frame_index < 3:
        raise ValueError(f"Short anchor history for {token}")
    with Path(q["raw_path"]).open("rb") as stream:
        frames = pickle.load(stream)
    past = frames[frame_index - 3:frame_index + 1]
    if ([frame["token"] for frame in past] != expected["history_frame_tokens"]
            or [int(frame["timestamp"]) for frame in past] != expected["published_timestamps_us"]):
        raise ValueError(f"History binding mismatch for {token}")
    scene = prepare_scene(past, current_token=token)
    values = risk_features(plan, scene, times=DEFAULT_TIMES, map_root=map_root)
    source = {
        "index": case["index"], "token": token, "prediction_path": str(path),
        "prediction_sha256": hashlib.sha256(raw).hexdigest(),
        "submitted_float32_sha256": hashlib.sha256(plan.tobytes()).hexdigest(),
        "raw_path": q["raw_path"], "frame_index": frame_index, "map": scene.location,
        "current_time_us": scene.timestamp_us, "action_seeds": case["action_seeds"],
    }
    return values, source


def build(manifest, predictions, output, map_root, *, follow=False, interval=10, preview=None):
    raw = manifest.read_bytes()
    m = json.loads(raw)
    manifest_sha = hashlib.sha256(raw).hexdigest()
    cases = sorted(m["cases"], key=lambda row: row["index"])
    tokens = [case["query"]["token"] for case in cases]
    if (m["source_split"] != "TEST" or m["expected_cases"] != CASES
            or tuple(m["branches"]) != BRANCHES or m["candidates_per_branch"] != SEEDS_PER_BRANCH
            or len(cases) != CASES or len(set(tokens)) != CASES
            or [c["index"] for c in cases] != list(range(CASES))):
        raise ValueError("Unexpected frozen NAVTEST geometry manifest")
    cases = cases[:preview]
    starts = monotonic()
    output.parent.mkdir(parents=True, exist_ok=True)
    risk = np.full((len(cases), len(BRANCHES), SEEDS_PER_BRANCH, len(FEATURE_NAMES)),
                   np.nan, dtype=np.float32)
    sources = {}
    while len(sources) < len(cases):
        ready_before = len(sources)
        for case in cases:
            index = case["index"]
            if index in sources:
                continue
            token = case["query"]["token"]
            prediction = predictions / f"{index // m['shard_size']:02d}" / f"{index:03d}-{token}.json"
            if not prediction.is_file():
                continue
            risk[index], sources[index] = _case_risk(case, prediction, manifest_sha, map_root)
        if len(sources) != ready_before or ready_before == 0:
            print(f"lockbox geometry {len(sources)}/{len(cases)} score-free prediction receipts", flush=True)
        if len(sources) < len(cases):
            if not follow:
                raise RuntimeError(f"Waiting for {len(cases) - len(sources)} score-free predictions")
            infer_state = predictions.parent / "infer-state.json"
            if infer_state.is_file() and json.loads(infer_state.read_bytes()).get("terminal"):
                raise RuntimeError("Inference stopped before the complete geometry input arrived")
            sleep(interval)
    if not np.isfinite(risk).all() or not (risk[..., 14] == 1).all():
        raise ValueError("Invalid geometry in frozen NAVTEST output")
    if _sha(manifest) != manifest_sha:
        raise ValueError("Frozen manifest changed during geometry build")
    for source in sources.values():
        if _sha(source["prediction_path"]) != source["prediction_sha256"]:
            raise ValueError(f"Prediction changed after geometry build for {source['token']}")
    action_seed = np.asarray([case["action_seeds"] for case in cases], dtype=np.uint32)
    _save_npz(output, token=np.asarray(tokens[:len(cases)], dtype="S16"), risk=risk,
              schema_version=SCHEMA_VERSION, feature_names=np.asarray(FEATURE_NAMES),
              branch=np.asarray(BRANCHES), times_s=DEFAULT_TIMES, action_seed=action_seed)
    _save_json(output.with_suffix(".json"), {
        "schema_version": SCHEMA_VERSION, "manifest": str(manifest), "manifest_sha256": manifest_sha,
        "predictions_root": str(predictions), "shape": list(risk.shape), "full": preview is None,
        "branches": list(BRANCHES), "feature_names": FEATURE_NAMES, "risk_sha256": _sha(output),
        "map_raster_sha256": {f.name: _sha(f) for f in sorted(map_root.glob("*.npz"))},
        "geometry_code_sha256": _sha(Path(__file__).with_name("risk_geometry.py")),
        "finalizer_code_sha256": _sha(__file__),
        "locations": dict(Counter(row["map"] for row in sources.values())),
        "sources": [sources[i] for i in range(len(cases))],
        "elapsed_s": monotonic() - starts,
    })
    print(f"complete {output} {list(risk.shape)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--output", type=Path, default=OUTPUT / "lockbox.npz")
    parser.add_argument("--map-root", type=Path, default=RASTER_ROOT)
    parser.add_argument("--follow", action="store_true", help="Wait for all score-free inference receipts")
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--preview", type=int)
    args = parser.parse_args()
    if args.preview is not None and (not 0 < args.preview < CASES or args.output == OUTPUT / "lockbox.npz"):
        parser.error("Use a separate output for a preview of 1–127 cases")
    if not 0 < args.interval <= 60:
        parser.error("Use a poll interval between 0 and 60 seconds")
    build(args.manifest, args.predictions, args.output, args.map_root, follow=args.follow,
          interval=args.interval, preview=args.preview)


if __name__ == "__main__":
    main()
