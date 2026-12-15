"""Select re-ranking strength on the frozen development panel and register the result."""

import argparse
from pathlib import Path
import sys

import numpy as np

from credit_inertia import CACHE, DEV, EVIDENCE, GRID, MODES, PLAN, SPECS, TASK, identity, metadata, publish, read
from credit_inertia_predict import BETA_NAMES, policy_names


NATIVE = TASK / "evidence/native/credit_inertia/TUNE-dev"
PRIOR = EVIDENCE / "registration.json"
NC = "no_at_fault_collisions"
DAC = "drivable_area_compliance"
TTC = "time_to_collision_within_bound"
GATES = (NC, DAC, "driving_direction_compliance", "traffic_light_compliance")
WEIGHTS = {"ego_progress": 5, TTC: 5, "lane_keeping": 2, "history_comfort": 2}
OBSERVED_BRAKE = -1.0
HARD_BRAKE = -2.0


def registration():
    return {
        "status": "PASS", "scope": "TUNE-dev", "count": 1577, "dev_manifest_sha256": identity(DEV),
        "model_spec_sha256": identity(SPECS), "source_train_panel_sha256": identity(PLAN),
        "modes": list(MODES), "beta": list(GRID), "penalty": "log(0.01 + 0.99*EC)", "command_budget": 64,
        "rule": "Within each protocol maximize native v2.2 score, ties to smaller beta",
        "sensitivity_rule": "same objective with PDMS and noEC decline no larger than 0.001 each",
        "hazard_strata": {
            "baseline_native_risk": "fixed unmodified K64 winner has native v2 TTC<1 or no-at-fault collision<1",
            "observed_brake": f"current observed longitudinal acceleration <= {OBSERVED_BRAKE} m/s^2",
            "hard_brake": f"first 1 s of simulated open-loop command has longitudinal acceleration <= {HARD_BRAKE} m/s^2",
        },
    }


def native(version, names, tokens):
    sys.path.insert(0, str(TASK / "src/native"))
    import score
    from paired_native import load_scores, native_rows

    root = NATIVE / version
    fields = score.V1_FIELDS if version == "v1.1" else score.V2_FIELDS
    refs = native_rows(root, names, "TUNE", version, tokens)
    result = {spec["name"]: load_scores(spec, tokens, tokens, fields, False).loc[tokens, list(fields)] for spec in refs}
    return result, {str(root / "summary.json"): identity(root / "summary.json"),
                    str(root / "seal.json"): identity(root / "seal.json")}


def no_ec(frame):
    gates = frame[list(GATES)].prod(axis=1)
    total = sum(frame[k] * amount for k, amount in WEIGHTS.items())
    return gates.to_numpy() * total.to_numpy() / sum(WEIGHTS.values())


def evaluate(out):
    prior = read(PRIOR)
    if prior != registration():
        raise ValueError("Development protocol changed after registration")
    pred = read(out / "PASS.json")
    motion = out / "motion.npz"
    if pred["status"] != "PASS" or pred["grid"] != prior["beta"] or pred["motion_sha256"] != identity(motion):
        raise ValueError("Motion diagnostics do not come from the frozen TUNE-dev policies")
    tokens = read(DEV)["tokens"]
    modes = tuple(pred["modes"])
    names = policy_names(modes)
    with np.load(motion, allow_pickle=False) as payload:
        if payload["token"].tolist() != tokens or payload["name"].tolist() != list(names):
            raise ValueError("Motion token/policy alignment differs from the proposal freeze")
        actions = payload["action_id"]
        brake = payload["min_ax_first_second"]
        distance = payload["executed_arc_m_4s"]
        observed_ax = payload["observed_ax"]
    v1, sources_1 = native("v1.1", names, tokens)
    v2, sources_2 = native("v2.2", names, tokens)
    official_risk = ((v2["base"][TTC] < 1) | (v2["base"][NC] < 1)).to_numpy()
    docs = metadata("TUNE-dev")
    sessions = np.asarray([docs[token]["session"] for token in tokens])
    subsets = {"all": np.ones(len(tokens), dtype=bool), "baseline_native_risk": official_risk,
               "observed_brake": observed_ax <= OBSERVED_BRAKE}
    results = {}
    for i, name in enumerate(names):
        table = v2[name]
        metric_list = {"epdms": table["score"].to_numpy(), "pdms": v1[name]["score"].to_numpy(),
                       "noec": no_ec(table), "nc": table[NC].to_numpy(), "dac": table[DAC].to_numpy(),
                       "ttc": table[TTC].to_numpy(), "progress": table["ego_progress"].to_numpy(),
                       "ec": table["two_frame_extended_comfort"].to_numpy(),
                       "min_ax_first_second_mps2": brake[:, i], "hard_brake_fraction": brake[:, i] <= HARD_BRAKE,
                       "executed_arc_m_4s": distance[:, i], "action_changed": actions[:, i] != actions[:, 0]}
        by_group = {}
        for group, mask in subsets.items():
            sample = {key: values[mask] for key, values in metric_list.items()}
            by_group[group] = {"observations": int(mask.sum()), "recordings": len(set(sessions[mask])),
                               **{key: float(np.nanmean(values)) if np.isfinite(values).any() else None
                                  for key, values in sample.items()}}
        results[name] = by_group
    reference = results["base"]["all"]
    chosen = {}
    for mode in modes:
        candidates = [(beta, f"{mode}-{label}" if beta else "base") for beta, label in zip(GRID, BETA_NAMES, strict=True)]
        ranked = sorted(candidates, key=lambda item: (-results[item[1]]["all"]["epdms"], item[0]))
        allowed = [(beta, name) for beta, name in ranked if all(
            results[name]["all"][key] >= reference[key] - 0.001 for key in ("pdms", "noec"))]
        chosen[mode] = {"primary_beta": ranked[0][0], "primary_policy": ranked[0][1],
                        "constrained_beta": allowed[0][0], "constrained_policy": allowed[0][1]}
    publish(EVIDENCE / "TUNE-dev-selection.json", {
        "status": "PASS", "scope": "TUNE-dev", "registration_sha256": identity(PRIOR),
        "prediction_seal_sha256": identity(out / "PASS.json"), "native": sources_1 | sources_2,
        "selected": chosen, "scores": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "select"))
    parser.add_argument("--predictions", type=Path, default=CACHE / "TUNE-dev/predictions")
    args = parser.parse_args()
    if args.phase == "register":
        publish(PRIOR, registration())
    else:
        evaluate(args.predictions)
