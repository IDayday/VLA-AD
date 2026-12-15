"""Compare bounded fresh native IL predictions to the historical same-seed trajectories."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from features_data import RECOG, TASK, read_json
from features_pack import sha


BASE = RECOG / "1102-navsim_v2_epdms_evaluation/il_baseline"


def audit(path):
    values = read_json(path)
    receipt = read_json(path.with_suffix(".receipt.json"))
    if len(values) != receipt["count"] or not 0 < len(values) <= 16:
        raise ValueError("Historical comparison is restricted to a bounded engineering sample")
    expected_seed = read_json(BASE / "resources/MODEL.json")["root_seed"]
    if receipt["seed"] != expected_seed:
        raise ValueError("Fresh and historical root seeds differ")
    split = receipt["split"]
    rows = []
    for token, values_now in values.items():
        historical = read_json(BASE / "predictions" / split / token / "COMPLETE.json")
        artifact = Path(historical["artifact"]["path"])
        if sha(artifact) != historical["artifact"]["sha256"]:
            raise ValueError(f"Historical trajectory artifact changed at {token}")
        with np.load(artifact, allow_pickle=False) as data:
            values_then = data["trajectories"][historical["noises"].index(receipt["noise"])]
        delta = np.asarray(values_now, np.float64) - values_then
        xy = np.linalg.norm(delta[:, :2], axis=1)
        yaw = np.abs(np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2])))
        rows.append({
            "token": token, "max_xy_m": float(xy.max()), "endpoint_xy_m": float(xy[-1]),
            "rmse_xy_m": float(np.sqrt(np.mean(xy ** 2))),
            "max_yaw_rad": float(yaw.max()), "historical_file": str(artifact),
        })
    warm = receipt["per_scene"][1:]
    return {
        "split": split, "samples": len(rows), "seed": receipt["seed"], "noise": receipt["noise"],
        "max_xy_m": max(row["max_xy_m"] for row in rows),
        "median_endpoint_xy_m": median(row["endpoint_xy_m"] for row in rows),
        "max_yaw_rad": max(row["max_yaw_rad"] for row in rows),
        "warm_frontend_p50_s": median(row["frontend_s"] for row in warm),
        "warm_head_p50_s": median(row["head_s"] for row in warm),
        "warm_total_p50_s": median(row["frontend_s"] + row["head_s"] for row in warm),
        "peak_reserved_gib": receipt["peak_reserved_gib"], "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.parent != TASK / "records" or not out.name.startswith("features"):
        parser.error("Write under records/features*")
    samples = [audit(path) for path in args.predictions]
    with out.open("x", encoding="utf-8") as handle:
        json.dump({"scope": "DSW actual GPU raw-image native IL engineering", "samples": samples},
                  handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
