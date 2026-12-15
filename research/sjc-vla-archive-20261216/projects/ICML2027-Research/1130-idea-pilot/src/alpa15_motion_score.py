"""Cross Alpamayo 1.5 plans in the same local physical scorer used for Qwen."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from alpa15_motion_inputs import BRANCHES, PANEL, selected
from qwen_cohort import PILOT, digest, read, write_local
from world_view_inputs import require
import motion_native

RESULTS = PILOT / "results/world-motion-alpa15"


def export(case, entry, inference, output):
    raw = read(inference)
    require(raw["case"] == entry and set(raw["branches"]) == set(BRANCHES), "Native result does not match its frozen cells")
    rows = {}
    for branch, evidence in raw["branches"].items():
        native = np.asarray(evidence["native_trajectory_forward_left_yaw"])
        rt = np.asarray(evidence["native_relative_times_us"])
        require(native.shape == (64, 3) and np.isfinite(native).all()
                and np.array_equal(rt, (np.arange(64) + 1) * 100_000), "Unexpected Alpamayo native controller clock")
        control = np.column_stack((-native[4:40:5, 1], native[4:40:5, 0]))
        require(np.allclose(control, evidence["control_plan_right_forward"], rtol=0, atol=1e-7),
                "Common physical controller clocks disagree with the Alpamayo native adapter")
        rows[branch] = {"world": branch, "head": "alpa15", "seed": evidence["expert_noise"]["seed"],
                        "expert_noise_sha256": evidence["expert_noise"]["sha256"], "reasoning": evidence["assistant_text"],
                        # Keep the same declared five-second reference as motion_native.py.
                        "native_trajectory": native[:50].tolist()}
    require(len({(row["seed"], row["expert_noise_sha256"]) for row in rows.values()}) == 1
            and next(iter(rows.values()))["seed"] == entry["action_seed"], "Action noise changed across cells")
    provenance = {"native_result_sha256": digest(inference), "case_id": case["id"], "reference_horizon_s": 5.0}
    write_local(output / "ACTIONS.json", {**provenance, "actions": [rows[branch] for branch in ("slow", "fast")]})
    write_local(output / "REPEATED_CURRENT.json", {**provenance, "actions": [rows["repeated_current"]]})


def run(args):
    result = RESULTS / ("smoke" if args.smoke else "panel")
    output = RESULTS / ("physics-smoke" if args.smoke else "physics")
    layout = output / "scorer-input"
    expected = selected(args.cases or ())
    observations = []
    for entry, case in expected:
        path = result / f"{case['id']}.json"
        if not path.is_file():
            observations.append({"id": case["id"], "state": "inference_missing"})
            continue
        output_file = output / "alpa15" / f"{case['id']}.json"
        index = output / "binding" / f"{case['id']}.json"
        binding = {"source_sha256": digest(path), "manifest_sha256": digest(PANEL), "scorer_sha256": digest(Path(motion_native.__file__))}
        if index.exists():
            require(read(index) == binding, "Scored Alpamayo cell has a different evidence source")
        if not output_file.exists():
            export(case, entry, path, layout / "rendered" / case["id"])
            write_local(index, binding)
            with patch.object(motion_native, "ROOT", layout), patch.object(motion_native, "OUT", output):
                require(motion_native.evaluate(case, "alpa15", include_static=True), "Shared physics scorer did not finish")
        observations.append({"id": case["id"], "state": "complete", "receipt_sha256": digest(output_file)})
    complete = sum(row["state"] == "complete" for row in observations)
    write_local(output / "coverage.json", {"planned": len(expected), "complete": complete, "observations": observations})
    print(f"Alpamayo 1.5 matched-action physical scoring: {complete}/{len(expected)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
