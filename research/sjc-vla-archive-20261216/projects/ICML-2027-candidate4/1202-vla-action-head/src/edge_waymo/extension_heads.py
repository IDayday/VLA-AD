"""Freeze and run a new source-domain head on exact replayed Waymo features."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re

from common import FREEZE, HERE, OUT, RUNTIME, TASK, bind, once, read, sha


ROOT = OUT / "extensions"
DRIVOR = TASK / "runtime/edge-full-controls/trained-v1/sft-g2/drivor-v1-270991/weights.pt"
DRIVOR_PROGRAM = TASK / "src/edge_student/model.py"
DRIVOR_SHA = "3c45a4d873017d252a2c1ebfad6ded3e35df36df9b1781802953829b408e4e14"


def load_plugin(path):
    spec = spec_from_file_location("frozen_waymo_extension", path)
    plugin = module_from_spec(spec)
    spec.loader.exec_module(plugin)
    return plugin


def freeze(arm, checkpoints, program, proof, expected):
    if arm == "g2-drivor":
        checkpoints, program, proof, expected = DRIVOR, DRIVOR_PROGRAM, DRIVOR.with_name("complete.json"), DRIVOR_SHA
        origin = read(proof)
        identity = origin["identity"]
        if (origin["status"] != "FULL_A_WEIGHTS_FROZEN" or identity["bone"] != "sft-g2" or
                identity["method"] != "drivor-v1" or identity["rows"] != 72075 or
                origin["weights_sha256"] != DRIVOR_SHA):
            raise ValueError("Unrecognized frozen strong DrivoR direct control")
    if not all((checkpoints, program, proof, expected)):
        raise ValueError("The source-domain frozen model requires weights, a policy program, proof and weight SHA")
    paths = [p.resolve() for p in (checkpoints, program, proof)]
    for path in paths:
        if not path.is_relative_to(TASK):
            raise ValueError(f"Model or policy outside the source research project: {path}")
    weight, implementation, source_proof = (bind(p) for p in paths)
    if weight["sha256"] != expected or expected not in Path(source_proof["path"]).read_text():
        raise ValueError("The prespecified source proof does not hold the bound model identity")
    once(ROOT / "heads" / arm / "freeze.json", {"status": "SOURCE_HEAD_FROZEN_BEFORE_WAYMO",
                                               "base_waymo_freeze_sha256": sha(FREEZE), "arm": arm,
                                               "weights": weight, "program": implementation, "proof": source_proof})


def check_frozen(arm):
    info = read(ROOT / "heads" / arm / "freeze.json")
    if (info["status"] != "SOURCE_HEAD_FROZEN_BEFORE_WAYMO" or info["base_waymo_freeze_sha256"] != sha(FREEZE) or
            any(sha(info[k]["path"]) != info[k]["sha256"] for k in ("weights", "program", "proof"))):
        raise ValueError(f"Frozen arm source changed: {arm}")
    return info


def infer(arm, profile):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    feature_file = ROOT / profile / "features-complete.json"
    feature = read(feature_file)
    if feature["status"] != "FEATURE_REPLAY_BITWISE_ACCEPTED" or feature["freeze_sha256"] != sha(FREEZE):
        raise ValueError("The exact, verified feature replay is required")
    cfg = check_frozen(arm)
    folder = ROOT / "heads" / arm
    source = load_plugin(cfg["program"]["path"])
    weights = Path(cfg["weights"]["path"])
    if arm == "g2-drivor":
        model = source.make_head("drivor-v1").eval().requires_grad_(False)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        predict = model
    else:
        predict = source.load_policy(weights, device=torch.device("cpu"))
    trajectories = {}
    with torch.inference_mode():
        for key, row in feature["frames"].items():
            path = row["feature"]["path"]
            if sha(path) != row["feature"]["sha256"]:
                raise ValueError(f"Changed feature bytes: {key}")
            with np.load(path, allow_pickle=False) as stored:
                z, query = [torch.from_numpy(stored[n]).view(torch.bfloat16)[None] for n in ("z", "query")]
                aux = torch.from_numpy(stored["aux"])[None]
                plan = predict(z, query, aux)
            if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
                raise ValueError(f"Invalid source-head native waypoints: {key}")
            trajectories[key] = plan[0].float().tolist()
    once(folder / profile / "predicted.json", {"arm": arm, "freeze": bind(folder / "freeze.json"),
                                               "paired_feature_manifest": bind(feature_file),
                                               "trajectories": trajectories})


def score(arm, profile):
    import numpy as np

    from score_validation import (GRID, HEAD, combine, evaluate, interpolate, pad_to_five, paired_intervals,
                                  round_trip, short_scores, waypoints)

    cfg = check_frozen(arm)
    folder = ROOT / "heads" / arm / profile
    predictions_file = folder / "predicted.json"
    predictions = read(predictions_file)
    base = OUT / profile
    done = read(base / "accepted.json")
    if (done["freeze_sha256"] != cfg["base_waymo_freeze_sha256"] or
            sha(predictions["paired_feature_manifest"]["path"]) != predictions["paired_feature_manifest"]["sha256"]):
        raise ValueError("Head evaluation no longer matches the Waymo paired acceptance")
    label_path = RUNTIME / "labels.json"
    labels = read(label_path)
    base_rows = read(base / "row-scores.json")["rfs"]
    if set(predictions["trajectories"]) != set(base_rows["native-soft-mix"]):
        raise ValueError("Supplementary head population changed")
    label_subset = {k: labels[k] for k in predictions["trajectories"]}
    tapered, short = {}, {}
    for key, raw in predictions["trajectories"].items():
        native = waypoints(np.asarray(raw, dtype=np.float64), HEAD)
        tapered[key] = pad_to_five(native)
        short[key] = interpolate(native, HEAD, GRID[:16])
    proto = folder / "validation.pb"
    decoded = round_trip(tapered, proto)
    rows = {row["frame_name"]: row for row in evaluate(decoded, label_subset)["frames"]}
    geometry = short_scores(short, label_subset)
    frozen = read(FREEZE)
    full = profile == "dlc"
    sets = {"paired": list(label_subset)}
    if full:
        sets["complete_history_only"] = [key for key in label_subset if key not in frozen["padding_targets"]]
    results = {}
    for cohort, keys in sets.items():
        categories = {}
        for key in keys:
            categories.setdefault(labels[key]["category"], []).append(key)
        result = combine(rows, categories)
        result["common_4s"] = {name: float(np.mean([geometry[key][name] for key in keys]))
                               for name in next(iter(geometry.values()))}
        comparison = {name: paired_intervals({"native-soft-mix": rows, "original": base_rows[name]}, categories,
                                             full)["original"] for name in base_rows}
        result["paired_deltas"] = {name: {"extension_minus_comparator": values["main_minus_comparator"],
                                          "ci95": values["ci95"]} for name, values in comparison.items()}
        results[cohort] = result
    once(folder / "row-scores.json", {"rfs": rows, "common_4s": geometry})
    once(folder / "accepted.json", {"status": "WOD_EXTENSION_PAIRED_ACCEPTED", "arm": arm, "results": results,
                                    "predictions": bind(predictions_file), "base_acceptance": bind(base/"accepted.json"),
                                    "protobuf": bind(proto), "row_scores": bind(folder/"row-scores.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "infer", "score"))
    p.add_argument("arm")
    p.add_argument("--weights", type=Path)
    p.add_argument("--program", type=Path)
    p.add_argument("--proof", type=Path)
    p.add_argument("--weight-sha")
    p.add_argument("--profile", choices=("dsw","dlc"), default="dlc")
    o = p.parse_args()
    if not re.fullmatch("[a-z0-9][a-z0-9-]*", o.arm):
        p.error("provide an unambiguous arm name")
    if o.phase == "freeze":
        freeze(o.arm, o.weights, o.program, o.proof, o.weight_sha)
    elif o.phase == "infer":
        infer(o.arm, o.profile)
    else:
        score(o.arm, o.profile)
