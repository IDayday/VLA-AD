"""Export the full-recording B local-consensus policies to Waymo and HUGSIM."""

import argparse
from pathlib import Path
from unittest.mock import patch

import transfer_new


TASK = Path(__file__).resolve().parents[2]
SOURCE = TASK / "runtime/edge-local-consensus"
ARMS = ("local-nominee", "local-transfer", "local-hard-behavior", "local-drivor-mean")
EXPECTED = ("behavior-pull-e80-r400", "behavior-local-pull-e80-r400", "hard-behavior", "drivor-mean")


def bind(arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown local-consensus arm: {arm}")
    read, digest, unchanged = transfer_new.read, transfer_new.digest, transfer_new.unchanged
    frozen = SOURCE / "frozen-policy.json"
    policy = read(frozen)
    design = SOURCE / "evaluations/design"
    exports_path = design / "exports.json"
    exports = read(exports_path)
    if (policy["status"] != "FULL_DESIGN_FROZEN_FOR_CONFIRMATION" or policy["rows"] != 6843
            or policy["full_source_extended_comfort"] != 5675 or exports["rows"] != 6843
            or policy["source"] != digest(exports_path) or digest(design / "tokens.npz") != exports["panel"]):
        raise ValueError("Expected the fixed 6,843-scene, full-recording B selection")
    for proto in ("v1", "v2"):
        path = design / f"native-{proto}" / "complete.json"
        scores = read(design / f"{proto}-verified.json")
        native = read(path)
        if (scores["native"] != digest(path) or scores["rows"] != 6843 or native["scenes"] != 6843
                or scores["means"] != policy["design"][proto]
                or {k: v["sha256"] for k, v in native["predictions"].items()} != exports["files"]):
            raise ValueError(f"The full-recording source B {proto} input or evaluation changed")
        if proto == "v2" and (scores["extended_comfort"] != 5675 or
                              {m["metric_counts"]["two_frame_extended_comfort"]
                               for m in native["models"].values()} != {5675}):
            raise ValueError("Source B extended-comfort coverage changed")

    choices = (policy["single_nomination"], policy["transfer_nomination"], "hard-behavior", "drivor-mean")
    if choices != EXPECTED:
        raise ValueError("The preregistered transfer nominations changed")
    position = ARMS.index(arm)
    candidate = choices[position]
    original = SOURCE / "policies" / candidate / "hug-entry.json"
    entry = read(original)
    if (candidate not in policy["formal_arms"] or entry["method"] != candidate
            or any(digest(Path(entry[k])) != entry[k + "_sha256"] for k in ("plugin", "weights"))
            or read(Path(entry["weights"])) != {"name": candidate, "freeze": digest(frozen)}):
        raise ValueError(f"The local-consensus policy changed: {candidate}")
    path = transfer_new.R / "policies" / arm / "hug-entry.json"
    unchanged(path, entry)
    unchanged(path.with_name("source-nomination.json"), {
        "family": "local-consensus", "role": ("overall", "transfer", "hard-behavior", "drivor-mean")[position],
        "name": candidate, "source_rows": 6843, "source_extended_comfort": 5675,
        "decision_sha256": digest(frozen), "source_entry": digest(original), "external_entry": digest(path),
    })
    return path, entry


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("bind", "waymo"))
    cli.add_argument("arm", nargs="+", choices=ARMS)
    args = cli.parse_args()
    if args.action == "bind":
        for name in args.arm:
            bind(name)
    else:
        with patch.object(transfer_new, "bind", bind):
            for name in args.arm:
                transfer_new.waymo(name)
