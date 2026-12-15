"""Apply source-only clearance models to the fixed natural-log menu without opening scores."""

from pathlib import Path

import joblib
import numpy as np

from feedback_data import TASK
from motion_clearance import act
from motion_metric_readout import optics
from qwen_cohort import digest, read, write_local

OUT = TASK / "results/navsim-motion-transfer"
SOURCE = TASK / "results/motion-clearance/ssdlite"
MODELS = ("joint", "independent", "direct", "width")
SPEED_OFFSETS = np.array([-1.5, 0.0, 1.5])
WEIGHTS = np.array([0.2, 0.6, 0.2])
PRIMARY = "joint_history_applicable"


def observed_speed(row):
    ego_speed = float(row["static12"][0])
    if row["no_front_vehicle_detected"]:
        return ego_speed, "ego_no_vehicle"
    texture = row["texture"]
    if sum(texture["valid"]) >= 2:
        _, estimate = optics(texture)
        if np.isfinite(estimate):
            return estimate, "template_width_quadratic"
    detector = row["ssdlite_history_speed_mps"]["speed_quadratic_mps"]
    if detector is not None and np.isfinite(detector):
        return float(detector), "ssdlite_quadratic"
    return ego_speed, "ego_missing_speed"


def support(value):
    centre = float(np.clip(value, 0, 30))
    return np.clip(centre + SPEED_OFFSETS, 0, 30)


def choose(row, models, names):
    static = np.asarray(row["static12"], dtype=float)
    paths = np.asarray(row["candidate_local_xy_yaw_17"], dtype=float)
    if static.shape != (12,) or paths.shape != (2, 17, 3) or not np.isfinite(static).all():
        raise ValueError(f"Malformed clearance features for {row['token']}")
    speed, method = observed_speed(row)
    grid = {"current": support(static[0]), "history": support(speed)}
    choices, calls = {}, {}
    has_track = not row["no_front_vehicle_detected"]
    applicable = row["physical_applicability"]
    for name in MODELS:
        for observation, points in grid.items():
            selected = act(models[name], static, paths, points, WEIGHTS)
            prefix = f"{name}_{observation}"
            choices[prefix + "_all"] = names[selected]
            choices[prefix + "_applicable"] = names[selected if applicable else 0]
            calls[prefix + "_all"] = observation == "history" and has_track
            calls[prefix + "_applicable"] = observation == "history" and applicable
    return {"token": row["token"], "session": row["session"], "physical_applicability": applicable,
            "speed_rule_history": method, "speed_support_mps": {k: v.tolist() for k, v in grid.items()},
            "choices": choices, "calls": calls}


def main():
    input_file = OUT / "clearance-inputs.json"
    check = read(OUT / "clearance-inputs-acceptance.json")
    inputs = read(input_file)
    input_sha = digest(input_file)
    if (check["status"] != "accepted" or check["inputs_sha256"] != input_sha or not inputs["complete"]
            or len(inputs["rows"]) != 128 or inputs["candidate_names"] != ["current_p", "current_retimed"]):
        raise ValueError("Clearance inputs differ from the accepted public-observation export")
    checkpoint = SOURCE / "dev.joblib"
    metadata = SOURCE / "frozen.json"
    binding = read(metadata)
    if binding["fits"]["dev"]["sha256"] != digest(checkpoint):
        raise ValueError("HUGSIM source checkpoint differs from the export receipt")
    model_src = Path(__file__).with_name("motion_clearance.py")
    if binding["source_hash"] != digest(model_src):
        raise ValueError("Current clearance implementation differs from the fitting code")
    models = joblib.load(checkpoint)
    if set(models) != set(MODELS):
        raise ValueError("Expected the locked source joint, independent, direct, and width models")
    rows = [choose(row, models, inputs["candidate_names"]) for row in inputs["rows"]]
    choice_path = OUT / "clearance-choices.json"
    result = {"schema": "navsim_motion_clearance_choices_v1", "manifest_sha256": inputs["manifest_sha256"],
              "inputs_sha256": input_sha, "model_checkpoint_sha256": digest(checkpoint),
              "model_binding_sha256": digest(metadata), "primary_policy": PRIMARY,
              "primary_references": ["current_p", "history_p"], "speed_offsets_mps": SPEED_OFFSETS.tolist(),
              "speed_weights": WEIGHTS.tolist(), "speed_bounds_mps": [0, 30],
              "code_sha256": {p.name: digest(p) for p in (Path(__file__), model_src,
                      Path(__file__).with_name("motion_metric_readout.py"))}, "rows": rows}
    if choice_path.exists():
        if read(choice_path) != result:
            raise ValueError("Frozen clearance choices changed; retain previous choices")
    else:
        write_local(choice_path, result)
    write_local(OUT / "clearance-choices-lock.json", {"status": "locked", "cases": len(rows),
                "policies": len(rows[0]["choices"]), "primary_policy": PRIMARY,
                "choices_sha256": digest(choice_path), "inputs_sha256": input_sha, "official_scores_read": False})
    print(f"Locked {len(rows)} cases and {len(rows[0]['choices'])} policy variants", flush=True)


if __name__ == "__main__":
    main()
