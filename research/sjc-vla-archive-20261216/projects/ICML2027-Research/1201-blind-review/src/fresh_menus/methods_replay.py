"""Replay anonymous physical-endpoint receipts with Python's standard library."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median


ACCELERATIONS = ((-2, -2), (-.8, -.8), (0, 0), (1.2, 1.2), (1.6, -2), (-1.6, 2))
DT = .25
STEPS = 16
WORLDS = 6
SLOTS = 10


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def programs(initial_speed):
    """Integrate each two-piece longitudinal program, including velocity saturation."""
    result = []
    for pair in ACCELERATIONS:
        distances = [0.0]
        speed = float(initial_speed)
        for step in range(STEPS):
            acc = pair[step // 8]
            bound = 15 if acc > 0 else 0
            change = DT if acc == 0 else min(DT, max(0., (bound - speed) / acc))
            next_speed = speed + acc * change
            distances.append(distances[-1] + speed * change + .5 * acc * change * change + next_speed * (DT - change))
            speed = min(15, max(0, next_speed))
        result.append(distances)
    return result


def profile_digest(values):
    vector = [f"{float(v):.9f}" for row in values for v in row]
    return hashlib.sha256(",".join(vector).encode()).hexdigest()


def endpoint(step, flags):
    """The native success flag wins at a coincident first terminal step."""
    require(type(step) is int and 1 <= step <= STEPS and type(flags) is int and 0 <= flags < 16,
            "Bad terminal step or flags")
    require(step == STEPS or flags != 0, "An early stop needs a physical terminal event")
    front_background_route = flags & 7
    goal = flags & 8
    return int(bool(front_background_route) and not goal)


def compare_grid(row):
    native = row["first_terminal"]
    independent = row["independent_geometry_mask"]
    require(len(native) == WORLDS * SLOTS and len(independent) == 15 and
            all(c in "0123456789abcdef" for c in independent), "Malformed complete grid")
    mask = int(independent, 16)
    labels = [endpoint(*event) for event in native]
    require(all(bit == (mask >> i) & 1 for i, bit in enumerate(labels)),
            "Native and independent geometry outcomes differ")
    alias = row["aliases"]
    require(len(alias) == SLOTS and all(type(a) is int and 0 <= a <= i and alias[a] == a
                                     for i, a in enumerate(alias)), "Malformed exact-control aliases")
    require(all(labels[w * SLOTS + a] == labels[w * SLOTS + alias[a]] for w in range(WORLDS) for a in range(SLOTS)),
            "Identical applied controls have different target labels")
    require(profile_digest(programs(row["initial_actor_speed_m_s"])) == row["prescribed_motion_sha256"],
            "Program displacement differs")
    parity = row["render_reset_parity"]
    require([(w, a, rendered) for w, a, rendered, _, _ in parity] ==
            [(0, 0, False), (5, 9, True), (0, 0, True), (5, 9, False)], "Missing native reset/render pair")
    for w, a, _, step, flags in parity:
        require([step, flags] == native[w * SLOTS + a] and endpoint(step, flags) == labels[w * SLOTS + a],
                "Rendering or reset changed the endpoint or time")
    return labels


def results(data, provenance):
    require(data["schema_version"] == provenance["schema_version"] == 1 and len(data["slot_names"]) == SLOTS
            and len(data["world_names"]) == WORLDS, "Unknown method release schema")
    rows = data["rows"]
    require(len({r["anchor"] for r in rows}) == len(rows), "Repeated anonymous anchor")
    require(all(r["split"] in ("train", "test") for r in rows), "Unknown experimental split")
    train = {r["recording"] for r in rows if r["split"] == "train"}
    test = {r["recording"] for r in rows if r["split"] == "test"}
    require(not train.intersection(test), "Training and test recordings overlap")
    outputs = {}
    for key in ("train", "test"):
        cases = [r for r in rows if r["split"] == key]
        observed_labels = []
        variation = 0
        native_total = 0
        repeated = 0
        corpus = Counter(r["corpus"] for r in cases)
        for case in cases:
            labels = compare_grid(case)
            observed_labels.extend(labels)
            risks = [sum(labels[i::SLOTS]) for i in range(SLOTS)]
            variation += len(set(risks)) > 1
            native_total += len(case["first_terminal"])
            repeated += len(case["render_reset_parity"])
            require(set(case["time_s"]) == {"native_rollouts", "parity_rollouts", "whitebox_after_index", "total"}
                    and all(math.isfinite(v) and v >= 0 for v in case["time_s"].values()), "Invalid measured timing")
        recordings = {r["recording"] for r in cases}
        historically_observed = {r["recording"] for r in cases if r["historically_evaluated_recording"]}
        reference = provenance["expected"][key]
        require((len(cases), len(recordings), native_total) ==
                (reference["anchors"], reference["recordings"], reference["native_cells"]), "Incomplete split")
        execution = dict(Counter(r["execution"] for r in cases))
        require(execution == reference["execution"], "Execution scope differs from acceptance")
        outputs[key] = {
            "anchors": len(cases), "recordings": len(recordings), "anchors_by_corpus": dict(corpus),
            "historically_evaluated_recordings": len(historically_observed),
            "native_cells": native_total, "matching_independent_cells": len(observed_labels),
            "failure_cells": sum(observed_labels), "anchors_with_different_slot_failure_counts": variation,
            "execution": execution,
            "extra_reset_and_render_calls": repeated,
            "unique_control_count_histogram": dict(Counter(len(set(r["aliases"])) for r in cases)),
            "total_target_s_median": median(r["time_s"]["total"] for r in cases)}
    gate = provenance["gate"]
    require(gate["runtime_bound_to_prediction_and_public"] and gate["rows_bound_to_prediction_and_public"] and
            0 <= gate["native_worker_start_seconds_after_lock"] <= gate["first_truth_receipt_seconds_after_lock"]
            <= gate["accepted_seconds_after_lock"], "Prospective execution chronology is inconsistent")
    require([v["phase"] for v in provenance["stages"]] == ["train", "test-public", "test-truth"] and
            {v["node_code"] for v in provenance["stages"]} == {"node-01"} and
            all(v["physical_devices"] == 16 and v["completed"] for v in provenance["stages"]),
            "Malformed formal allocation receipt")
    return {"splits": outputs, "training_test_recording_overlap": 0, "prospective_gate": gate,
            "total_actual_calls": sum(v["native_cells"] + v["extra_reset_and_render_calls"] for v in outputs.values())}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    args = cli.parse_args()
    folder = args.data
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for file, expected in manifest["sha256"].items():
        require(Path(file).name == file and hashlib.sha256((folder / file).read_bytes()).hexdigest() == expected,
                f"File changed: {file}")
    answer = results(json.loads((folder / "records.json").read_bytes()),
                     json.loads((folder / "provenance.json").read_bytes()))
    print(json.dumps(answer, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
