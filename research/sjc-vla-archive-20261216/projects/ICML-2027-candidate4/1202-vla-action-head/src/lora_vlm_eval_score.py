"""Hand verified paired online predictions to the existing multi-policy scorer."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from features_data import read_json
from lora_vlm_data import ref, runtime_path, signed
import score_policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--protocol", required=True, choices=("v1", "v2", "navhard"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--verify-scenes", type=int, default=2)
    parser.add_argument("--engineering", action="store_true")
    args = parser.parse_args()
    root = runtime_path(args.root)
    pairing = read_json(root / "comparison.json")
    if (pairing["profile"] != ref(root / "profile.json") or (args.protocol == "navhard") != (pairing["split"] == "NAVHARD")
            or pairing["engineering"] != args.engineering):
        raise ValueError("Expected the paired, frozen online predictions for this evaluation protocol")
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)) or args.verify_scenes < 0:
        raise ValueError("Unexpected CPU allocation or singleton checks")
    predictions = []
    for name, arm in pairing["arms"].items():
        p = arm["predictions"]
        signed(Path(p["path"]), p["sha256"])
        predictions.append(f"{name}={p['path']}")
    # The shared scorer keeps its normal implementation, with caches isolated to this run.
    score_policies.native.TASK = root
    score_policies.evaluate(SimpleNamespace(protocol=args.protocol, split=pairing["split"], predictions=predictions,
                                            smoke=args.engineering, panel=None, workers=args.workers,
                                            verify_scenes=args.verify_scenes, output=root / f"score-{args.protocol}"))


if __name__ == "__main__":
    main()
