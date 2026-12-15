"""Score the frozen TUNE calibration and its controls with the frozen official adapter."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from policy import CONSTRAINT, corrected_speeds, retime_plan, step_speeds


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/projection"))
import score_main as scorer
from clock_policy import clock_bank
from method import bank as residual_bank

ARMS = ("aa", "bb", "low", "constant", "unpaired", "reverse", "exact", "actual", "anchored",
        "free_clock", "rlsmooth", "posavg", "retime")
CALIBRATIONS = {"low": "phase", **{name: name for name in ("constant", "unpaired", "reverse", "exact", "actual")}}


def candidates(a, b, twist, fitted):
    clocks = clock_bank(a, b, twist)
    baseline = {name: clocks[name] for name in ("aa", "bb", "anchored", "free_clock")}
    baseline["rlsmooth"] = residual_bank(a, b, twist)["rlsmooth"]
    calibrated = {arm: retime_plan(b, fitted[name])[0] for arm, name in CALIBRATIONS.items()}
    return {**baseline, **calibrated}


def gains(output, fit):
    values = []
    for path in sorted((output / "inputs").glob("*.jsonl.gz")):
        raw = gzip.decompress(scorer.file_bytes(path))
        values.extend(json.loads(line)["candidates"]["bb"] for line in raw.splitlines())
    speeds = step_speeds(np.asarray(values))
    result = {}
    for arm, name in CALIBRATIONS.items():
        _, gain = corrected_speeds(speeds, fit[name])
        result[arm] = {"n": len(gain), "reduced": int(np.sum(gain < 1 - 1e-12)),
                       "zero": int(np.sum(gain <= 1e-12)), "mean": float(gain.mean())}
    detail = {"scenes": len(values), "arms": result}
    acceptance = scorer.read_json(output / "acceptance.json")
    if acceptance["scenes"] != detail["scenes"]:
        raise ValueError("Gain receipt coverage does not match scientific acceptance")
    scorer.v1.atomic_bytes(output / "gain-summary.json", scorer.v1.encode(detail))


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts, remaining = parser.parse_known_args()
    output = opts.output.resolve()
    if not output.is_relative_to(ROOT / "results/calibration"):
        parser.error("Use a task-local calibration results directory")
    payload = scorer.file_bytes(opts.fit)
    frozen = json.loads(payload)
    policy = Path(__file__).with_name("policy.py")
    if frozen["status"] != "accepted" or frozen["split"] != "TUNE" or frozen[
        "policy_sha256"
    ] != scorer.digest(scorer.file_bytes(policy)):
        raise ValueError("The fit does not match the frozen TUNE policy implementation")
    values = {label: np.asarray(block) for label, block in frozen["coefficients"].items()}
    if set(values) != set(CALIBRATIONS.values()) or any(
        not np.allclose(block @ CONSTRAINT.T, 0, rtol=0, atol=1e-9) for block in values.values()
    ):
        raise ValueError("Inconsistent calibration arms or clock constraints")
    manifest = {"fit_sha256": scorer.digest(payload), "tune_seed": frozen["seed"],
                "policy_sha256": frozen["policy_sha256"], "score_adapter_sha256": scorer.digest(scorer.file_bytes(Path(__file__))),
                "clock_control_sha256": scorer.digest(scorer.file_bytes(ROOT / "src/projection/clock_policy.py")),
                "arm_to_fit": CALIBRATIONS, "fit_anchors": frozen["scenes"], "fit_pairs": frozen["pairs"],
                "research_scope": "exploratory after examining native Qwen TEST speed profile"}
    output.mkdir(exist_ok=True, parents=True)
    path = output / "calibration-binding.json"
    encoded = scorer.v1.encode(manifest)
    if path.exists() and scorer.file_bytes(path) != encoded:
        raise ValueError(f"A different calibration fit was already bound at {path}")
    if not path.exists():
        scorer.v1.atomic_bytes(path, encoded)

    scorer.ARMS = ARMS
    scorer.bank = lambda a, b, twist: candidates(a, b, twist, values)
    sys.argv = [sys.argv[0], *remaining, "--output", str(output)]
    scorer.main()
    gains(output, values)


if __name__ == "__main__":
    main()
