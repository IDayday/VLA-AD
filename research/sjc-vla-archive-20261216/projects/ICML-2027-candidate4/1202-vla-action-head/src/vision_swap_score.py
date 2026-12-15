"""Run the existing singleton-verified official candidate scorer on the probe."""
import argparse
from pathlib import Path
import sys

from features_data import read_json
from features_pack import sha
from vision_swap import runtime_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=("v1", "v2"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--verify-per-scene", type=int, default=1)
    args = parser.parse_args()
    root = runtime_path(args.root)
    receipt = read_json(root / "prediction.json")
    source = root / "menus.npz"
    if receipt["status"] != "PASS_FACTUAL_PARITY" or sha(source) != receipt["menus_sha256"]:
        raise ValueError("Expected factual replay parity and unchanged trajectory inputs")
    import score_candidates as scorer

    scorer.native.TASK = root
    sys.argv = [sys.argv[0], "--protocol", args.protocol, "--split", "TUNE",
                "--input", str(source), "--output", str(root / args.protocol),
                "--workers", str(args.workers), "--batch-size", "32",
                "--verify-per-scene", str(args.verify_per_scene)]
    scorer.main()


if __name__ == "__main__":
    main()
