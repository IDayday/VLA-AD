"""Run the established one-model-per-device grid and check matched fusion exposure."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
from unittest.mock import patch

import continuous_grid
from features_data import TASK, read_json
from features_pack import sha
from fused_direct import MODES
from train_direct import dump


def validate(recipe):
    groups = defaultdict(list)
    names = set()
    for trial in recipe["trials"]:
        cfg = recipe["common"] | trial
        name = cfg["name"]
        if name in names or "/" in name or name.startswith("."):
            raise ValueError("Trials must have unique local names")
        names.add(name)
        groups[cfg["trainer"], cfg["seed"]].append(cfg)
    for group, variants in groups.items():
        block = [{k: v for k, v in cfg.items() if k not in ("name", "fusion")} for cfg in variants]
        if len(variants) != len(MODES) or {cfg["fusion"] for cfg in variants} != set(MODES) or any(
                item != block[0] for item in block[1:]):
            raise ValueError(f"Family {group} must share every setting except the fusion arm")
    return groups


def expose(path, layout, recipe_sha):
    checks = []
    for (trainer, seed), configs in layout.items():
        arms = {}
        signatures = set()
        for cfg in configs:
            folder = path / cfg["name"]
            row = read_json(folder / "complete.json")
            if (row["config"] != cfg or row["recipe_sha256"] != recipe_sha
                    or row["checkpoint_sha256"] != sha(folder / "weights.pt")
                    or row["predictions_sha256"] != sha(folder / "TUNE-plans.json")):
                raise ValueError(f"Published outputs do not match {cfg['name']}")
            signatures.add((row["first_exposure_sha256"], row["exposure_sha256"], row["scene_exposures"], row["parameters"]))
            arms[cfg["fusion"]] = row["checkpoint_sha256"]
        if len(signatures) != 1:
            raise ValueError(f"Fusion comparison has a different data course or capacity in {trainer}/{seed}")
        first, course, count, params = signatures.pop()
        checks.append({"trainer": trainer, "seed": seed, "first_exposure_sha256": first,
                       "draw_order_and_action_ids_sha256": course, "scene_exposures": count,
                       "same_parameters": params, "arms": arms})
    dump(path / "matched-exposure.json", {"status": "PASS_MATCHED_FUSED_GRID", "recipe_sha256": recipe_sha, "groups": checks})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", type=int, choices=(1, 16), required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    grid = args.grid.resolve()
    if not out.is_relative_to(TASK) or out == TASK:
        raise ValueError("Grid output must stay within this task package")
    layout = validate(read_json(grid))
    signature = sha(grid)
    raw = [__file__, "--grid", str(grid), "--out", str(out), "--devices", str(args.devices),
           "--trainer", str(Path(__file__).with_name("fused_direct_train.py")), "--processes-per-device", "1"]
    with patch.object(sys, "argv", raw):
        continuous_grid.main()
    if sha(grid) != signature:
        raise ValueError("Grid recipe changed during execution")
    expose(out, layout, signature)


if __name__ == "__main__":
    main()
