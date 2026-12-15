"""Run the registered Qwen warm or comparison grid and verify shared sampling."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
from unittest.mock import patch

import continuous_grid
from features_data import read_json
from features_pack import sha
from qwen_backbone import runtime_path
from qwen_backbone_train import FROM_SCRATCH, OBJECTIVES
from train_direct import dump


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", type=int, choices=(1, 3, 10, 12, 16), required=True)
    args = parser.parse_args()
    root = runtime_path(args.out)
    recipe = read_json(args.grid)
    digest = sha(args.grid)
    grouped = defaultdict(list)
    for trial in recipe["trials"]:
        case = recipe["common"] | trial
        grouped[case["seed"]].append(case)
    stage = recipe["common"]["stage"]
    compare = stage in ("comparison", "scratch")
    if recipe["common"]["init"] is not None:
        raise ValueError("No shared initial artifact may be supplied in a Qwen recipe")
    for configurations in grouped.values():
        if compare:
            objectives = OBJECTIVES if stage == "comparison" else FROM_SCRATCH
            if {case["objective"] for case in configurations} != set(objectives) or len(configurations) != len(objectives):
                raise ValueError("Each seed must contain exactly the prespecified static objectives")
            common = [{k: v for k, v in row.items() if k not in ("name", "objective", "pref_weight")}
                      for row in configurations]
            if any(item != common[0] for item in common[1:]):
                raise ValueError("Unmatched non-objective settings")
            if stage == "comparison":
                expected = common[0]["seed"] - 270690
                if common[0]["init"] is None or Path(common[0]["init"]).parent.name != f"reversal-s{expected}":
                    raise ValueError("Warm-start seed pairing changed")
    command = [__file__, "--grid", str(args.grid), "--out", str(root), "--devices", str(args.devices),
               "--trainer", str(Path(__file__).with_name("qwen_backbone_train.py"))]
    with patch.object(sys, "argv", command):
        continuous_grid.main()
    output = {}
    for seed, cases in grouped.items():
        receipts = [read_json(root / x["name"] / "complete.json") for x in cases]
        for cfg, receipt in zip(cases, receipts, strict=True):
            path = root / cfg["name"]
            if (receipt["recipe_sha256"] != digest or receipt["recipe"] != cfg or sha(path / "weights.pt") != receipt["checkpoint_sha256"]
                    or sha(path / "TUNE-plans.json") != receipt["predictions_sha256"]):
                raise ValueError("Grid result changed after publishing")
        signatures = {(p["first_exposure_sha256"], p["full_exposure_sha256"], p["initial_sha256"], p["scene_exposures"]) for p in receipts}
        if compare and len(signatures) != 1:
            raise ValueError("Objective comparison failed the equal exposure audit")
        output[str(seed)] = {"trials": [x["name"] for x in cases], "signatures": sorted(signatures)}
    dump(root / "matched-exposure.json", {"status": "complete", "stage": stage, "compare": compare, "equal_seed_groups": output})


if __name__ == "__main__":
    main()
