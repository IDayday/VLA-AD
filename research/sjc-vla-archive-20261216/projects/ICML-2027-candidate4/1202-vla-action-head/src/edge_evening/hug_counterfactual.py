"""Branch matched HUGSIM dynamics once after a reproduced common control prefix."""

import argparse
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from hug import simulator_run, plan, verify, FROZEN as OLD_PROTOCOL, REFERENCE
from hug_control_audit import CTRL, HARD, NOMINEE, RECENT, ROOT, position_delta
from hug_ungated import ALIAS, HOME, RESEARCH, TASK
from local_controls import NOMINEE as GATED
from transfer_new import read, digest, unchanged


OUT = ROOT / "intervention"
CONTROL = "same-epsilon-hard"
COMMON = "hard-behavior"
MAX_CASES = 8
IDENTITY_FIELDS = ("rgb_sha256", "capture_pixels_sha256", "ego_history_sha256", "tokenized_sha256",
                   "aux_sha256", "camera_ids", "camera_capture_offsets_us", "timestamp_us", "command")


def select():
    d = ROOT / ("paired-" + HARD + ".json")
    proof = read(d)
    if proof["episodes"] != 436 or proof["identical_initial_observation"] != 436 or proof["paired_control"] != HARD:
        raise ValueError("Requires the pre-specified paired full intervention trigger")
    if proof["metrics"]["hdscore"]["ci95"][1] >= 0:
        unchanged(OUT / "selected.json", {"status": "NO_SIGNIFICANT_NEGATIVE_HD_TRIGGER", "study": digest(RESEARCH), "audit": digest(d)})
        return
    def order(row):
        return row["first_meaningful_plan_step"], row["dataset"], row["mode"], row["scenario"]

    candidates = [r for r in proof["scenario_rows"] if r["first_meaningful_plan_step"] is not None
                  and r["control"]["completed_90p"] > r["nominee"]["completed_90p"]]
    candidates.sort(key=order)
    reconstructions, cases = set(), []
    for case in candidates:
        recon = case["reconstruction"]
        if recon in reconstructions:
            continue
        reconstructions.add(recon)
        cases.append({"scenario": case["scenario"], "reconstruction": recon, "source": case["dataset"],
                      "difficulty": case["mode"], "step": case["first_meaningful_plan_step"],
                      "native_reference": case["native_receipts"][1], "native_reference_trace": case["trace_receipts"][1],
                      "observed_prefix_equal": case["observed_controls_and_ego_before_plan_difference_equal"]})
        if len(cases) == MAX_CASES:
            break
    status = "SELECTED_FIXED_DIVERGENCES" if len(cases) >= 2 else "FEWER_THAN_TWO_DISTINCT_ELIGIBLE_RECONSTRUCTIONS"
    unchanged(OUT / "selected.json", {"status": status, "study": digest(RESEARCH), "audit": digest(d), "cases": cases})


def original_reference(case):
    p = RECENT / CTRL / HARD / "full/episodes" / HARD / case["scenario"]
    official, trace = p / "COMPLETE.json", p / "EDGE_TRACE.json"
    if digest(official) != case["native_reference"] or digest(trace) != case["native_reference_trace"]:
        raise ValueError("The recorded hard reference prefix changed")
    return read(official), read(trace)


def paired_case(case, data):
    a, b = (x["trace"] for x in data)
    p = case["step"]
    if min(len(a["steps"]), len(b["steps"])) <= p:
        raise ValueError("The native simulation ended before the branching decision")
    prior, fixed = original_reference(case)
    if any(x["native"]["yaml_sha256"] != prior["yaml_sha256"] or x["native"]["simulator_seed"] != prior["simulator_seed"] for x in data):
        raise ValueError("The native branching scenario or random stream changed")
    for i in range(p+1):
        z = a["steps"][i]; y = b["steps"][i]
        if any(z[k] != y[k] for k in IDENTITY_FIELDS):
            raise ValueError(f"The two branches saw different native observation inputs at step {i}")
    for i in range(p):
        if a["applied"][i] != b["applied"][i] or a["applied"][i] != fixed["applied"][i]:
            raise ValueError(f"The common hard prefix did not reproduce applied state at step {i}")
    for row, mode in zip((a, b), (CONTROL, GATED), strict=True):
        for i, step in enumerate(row["steps"]):
            expected = mode if i == p else COMMON
            if step["fixed_head_in_this_step"] != expected:
                raise ValueError("The common continuation did not use the same frozen policy")
    observations = [{k: v["steps"][p][k] for k in IDENTITY_FIELDS} for v in (a, b)]
    xy, yaw = position_delta(np.asarray(a["steps"][p]["native_plan"]), np.asarray(b["steps"][p]["native_plan"]))
    decisions = [x["applied"][p] for x in (a, b)]
    different = any(abs(decisions[0][k] - decisions[1][k]) > 1e-9 for k in ("acc", "steer_rate"))
    return {"case": case, "common_observation": observations[0], "prefix_steps": p,
            "same_observation_and_control_prefix": True, "native_plan_max_m": float(xy.max()), "native_plan_max_yaw_rad": float(yaw.max()),
            "different_actual_branch_control": different, "forced_branch_controls": decisions,
            "scores_hard_and_gated": [x["native"]["raw_official_scores"] for x in data],
            "native_receipts": [x["receipt"] for x in data]}


def launch(stage):
    pick = read(OUT / "selected.json")
    if pick["status"] != "SELECTED_FIXED_DIVERGENCES" or pick["study"] != digest(RESEARCH):
        raise ValueError("No accepted negative full-native trigger and fixed scene list")
    if stage == "expand":
        gate = OUT / "probe/paired.json"
        if read(gate)["status"] != "NATIVE_COMMON_PREFIX_TWO_EPISODES_VERIFIED":
            raise ValueError("First reproduce two distinct native interventions")
    rows = pick["cases"][:2] if stage == "probe" else pick["cases"][2:]
    out = OUT / stage
    top = out / "paired.json"
    if top.is_file():
        return
    entry = read(HOME / "hug-entry.json")
    if digest(Path(entry["plugin"])) != entry["plugin_sha256"] or digest(Path(entry["weights"])) != entry["weights_sha256"]:
        raise ValueError("The preregistered intervention weights or action code changed")
    old = read(REFERENCE / "protocol.json")
    all_cases = {x["scenario_id"]: x for x in simulator_run.case_rows(old)}
    simulator_run.simulator_environment(out, 0, any(all_cases[x["scenario"]]["load_HD_map"] for x in rows))
    sys.path.append(str(simulator_run.ALPA_SIM_CODE))
    import simulator
    from batch import check_case
    from nav_endpoint import install
    sys.path.append(str(simulator_run.EARLY))
    from hugsim_idm_limit import install as install_idm_limit
    install()
    recovery = install_idm_limit()
    open_process = subprocess.Popen
    injected = Path(__file__).with_name("hug_cf_actor.py")

    def open_cf(cmd, *args, **kwargs):
        argv = list(cmd)
        for i, piece in enumerate(argv):
            if piece == str(simulator_run.HERE / "actor.py"):
                argv[i] = str(injected)
        return open_process(argv, *args, **kwargs)

    output = []
    for case in rows:
        captured = []
        native_case = dict(all_cases[case["scenario"]], controller=CTRL)
        for tag, rule in (("hard", CONTROL), ("gated", GATED)):
            sub = out / "episodes" / case["scenario"] / tag
            checked = sub / "accepted.json"
            if not checked.is_file():
                if sub.exists():
                    sub.rename(sub.with_name(sub.name + "-interrupted-" + uuid4().hex))
                sub.mkdir(parents=True, exist_ok=False)
                cfg = {**old, "engineering": True,
                       "models": {ALIAS: {**entry, "intervention": {"step": case["step"], "forced": rule, "common_policy": COMMON}}}}
                spec = sub / "protocol.json"
                unchanged(spec, cfg)
                with patch.object(subprocess, "Popen", open_cf):
                    actor = simulator_run.create_actor(simulator.Actor, spec, ALIAS, sub / "actor.log")
                try:
                    actor.scenario = case["scenario"]
                    recovery.clear()
                    with simulator_run.trace_simulator(simulator, actor):
                        simulator.run_episode(actor, native_case, sub)
                    unchanged(sub / "EDGE_TRACE.json", {"steps": actor.steps, "applied": actor.applied,
                                                         "idm_endpoint_events": list(recovery)})
                    verify(sub, native_case, check_case)
                finally:
                    actor.close()
            native, accepted = verify(sub, native_case, check_case, accept=False)
            if accepted != read(checked):
                raise ValueError("Changed native intervention acceptance")
            captured.append({"native": native, "trace": read(sub / "EDGE_TRACE.json"), "receipt": digest(sub / "COMPLETE.json")})
        output.append(paired_case(case, captured))
    changed = sum(x["different_actual_branch_control"] for x in output)
    status = "NATIVE_COMMON_PREFIX_TWO_EPISODES_VERIFIED" if stage == "probe" and changed == 2 else "NATIVE_COMMON_PREFIX_" + stage.upper() + "_COMPLETE"
    unchanged(top, {"status": status, "registered_scenes": digest(OUT / "selected.json"), "controller": CTRL,
                    "cases": output, "real_control_changes": changed, "common_continuation": COMMON})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "probe", "expand"))
    a = parser.parse_args()
    if a.action == "select":
        select()
    else:
        launch(a.action)
