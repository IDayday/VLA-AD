"""Run the unchanged native HUG environment with the independently verified actor entry."""

import argparse
from pathlib import Path
from unittest.mock import patch

import hug
from hug_fixed_readout import ARMS, ROOT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "worker"))
    parser.add_argument("controller", choices=("corrected_heading_v1",))
    parser.add_argument("arm", choices=tuple(ARMS))
    parser.add_argument("stage", choices=("smoke", "full"))
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    original = ROOT / args.arm / "hug-entry.json"
    isolated = original.parent / "isolated/hug-entry.json"
    get, ref = hug.read, hug.file_ref

    def substitute(item):
        return isolated if Path(item) == original else item

    with (patch.object(hug, "read", lambda p: get(substitute(p))),
          patch.object(hug, "file_ref", lambda p: ref(substitute(p))),
          patch.object(hug, "__file__", str(Path(__file__).resolve()))):
        (hug.launch if args.action == "launch" else hug.work)(args)
