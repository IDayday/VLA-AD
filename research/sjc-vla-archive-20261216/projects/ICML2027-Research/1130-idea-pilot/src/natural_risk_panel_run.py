"""Run the risk panel's native action generator and freeze causal selectors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import joblib
import numpy as np

import navsim_native_bank_infer as original_infer
import navsim_native_bank_perception as original_perception
from motion_anchored_menu import retime
from motion_clearance import DirectCritic, geometry
from natural_risk_panel import MANIFEST, OUT, PLAN
from navsim_motion_clearance_choices import WEIGHTS
from navsim_motion_run import action
from navsim_native_bank import consensus_cost
from qwen_cohort import PILOT, digest, read, write_local
from qwen_runtime import QwenPilot, identity, torch
from world_pair_physics import DT, controls_for_native, rollout_ego

MODEL = PILOT / "results/motion-certificate-student/models/all/dev.joblib"
SOURCE_METHODS = ("complete", "four")
TARGET_NAMES = ("original_p", "mild_slowdown", "strong_slowdown", "mild_speedup", "native_seed1", "native_seed2", "native_seed3")
PROBES = ("probe_coast", "probe_plus1", "probe_minus1p5", "probe_minus3")
PROBE_ACCELERATIONS = (0.0, 1.0, -1.5, -3.0)
K = len(TARGET_NAMES)
REGISTRATION = OUT / "registration.json"
_MODELS = None


def token_path(folder, case):
    return OUT / folder / (case["query"]["token"] + ".json")


@contextmanager
def stage_lock(name):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (name + ".lock")).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def register():
    model_info = read(MODEL.with_suffix(".json"))
    if digest(MODEL) != model_info["sha256"] or not set(SOURCE_METHODS) <= set(model_info["methods"]):
        raise ValueError("The source student identities are different from the approved HUGSIM models")
    here = Path(__file__).parent
    inputs = [MANIFEST, PLAN, MODEL, MODEL.with_suffix(".json"), Path(__file__)]
    inputs += [here / name for name in ("qwen_runtime.py", "navsim_native_bank_infer.py", "navsim_native_bank_perception.py",
                                        "world_pair_physics.py", "motion_anchored_menu.py", "navsim_motion_clearance_choices.py")]
    info = {"manifest_sha256": digest(MANIFEST), "source_sha256": {str(p): digest(p) for p in inputs},
            "primary": "frozen complete student versus original p and medoid, full risk confirmation panel",
            "selectors": ["original_p", "medoid", *(f"{m}_{d}" for m in SOURCE_METHODS for d in ("all", "front"))],
            "target_candidates": list(TARGET_NAMES), "probe_candidates": list(PROBES), "probe_accel_mps2": list(PROBE_ACCELERATIONS),
            "retime_alphas": [.75, .4, 1.18], "observations": "natural real four exposures and observed ego and command only",
            "action_seeds": 4, "greedy_contexts_per_scene": 1, "relative_risk_readout": "fixed source expected contact times 17-point progress",
            "safety_semantics": "official NAVSIM no_at_fault_collisions exactly 1; other values treated as official collision event",
            "target_domain_fit": False, "candidate_scores_needed_for_selectors": False}
    if REGISTRATION.is_file() and read(REGISTRATION) != info:
        raise ValueError("Frozen risk-panel method or source files changed")
    write_local(REGISTRATION, info)


def verify_registration():
    spec = read(REGISTRATION)
    if any(digest(Path(path)) != val for path, val in spec["source_sha256"].items()):
        raise ValueError("A natural risk panel method changed after the freeze")
    return spec


def perception(limit):
    with patch.multiple(original_perception, MANIFEST=MANIFEST, ROOT=OUT):
        original_perception.run(limit)


def infer(limit):
    spec = verify_registration()
    sha = spec["manifest_sha256"]
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("Bind the one authorized DSW device")
    roster = read(MANIFEST)["cases"][:limit]
    binding = {"manifest_sha256": sha, "4_real_motion_exposures": True, "source": identity(), "head": "rl",
               "greedy_contexts_per_scene": 1, "K_native": 4}
    with stage_lock("inference"), patch.object(original_infer, "K", 4):
        lock = OUT / "inference-binding.json"
        if lock.is_file() and read(lock) != binding:
            raise ValueError("Inference changed after the native candidate lock")
        write_local(lock, binding)
        model = None
        start = monotonic()
        for i, case in enumerate(roster, 1):
            path = token_path("predictions", case)
            if path.is_file():
                native_receipt(case, sha)
                continue
            model = QwenPilot("rl") if model is None else model
            public_case = {k: case[k] for k in ("query", "scene", "session", "navigation_raw", "history_frame_tokens",
                                               "history_timestamps_us", "action_seeds")}
            record = original_infer.infer(model, public_case, sha)
            write_local(path, record)
            print(f"RL K=4 {i}/{len(roster)} {case['query']['token']} {record['timing']['total_s']:.2f}s", flush=True)
        print(f"Native coverage {len(roster)}/{len(read(MANIFEST)['cases'])}, elapsed={monotonic()-start:.2f}s", flush=True)


def native_receipt(case, sha):
    path = token_path("predictions", case)
    data = read(path)
    native = data["actions"]
    if (data["manifest_sha256"] != sha or data["token"] != case["query"]["token"]
            or [a["action_seed"] for a in native] != case["action_seeds"]
            or len({a["expert_noise_sha256"] for a in native}) != 4):
        raise ValueError(f"Malformed original Qwen action receipt for {case['query']['token']}")
    return data


def generated_targets(native):
    p = np.asarray(native[0]["native_trajectory"], dtype=np.float32)
    if 1.18 * 4 + (1 - 1.18) * (1 - np.exp(-4)) >= 5:
        raise ValueError("The speed-up target would pass the five-second original path by time four")
    rows = [native[0], *(action(native[0], retime(p, alpha)) for alpha in (.75, .4, 1.18)), *native[1:]]
    return [{**r, "candidate_name": name, "candidate_index": j} for j, (name, r) in enumerate(zip(TARGET_NAMES, rows, strict=True))]


def control_probes(ego):
    timeline = np.arange(17) * DT
    native_times = np.arange(1, 51) * .1
    rows = []
    for p, (name, nominal_acc) in enumerate(zip(PROBES, PROBE_ACCELERATIONS, strict=True)):
        speed = ego[3]
        commands = np.zeros((16, 2))
        for j in range(16):
            commands[j, 0] = max(nominal_acc, -speed / DT)
            speed += DT * commands[j, 0]
        actual = rollout_ego(ego, commands)[:, :3]
        q = actual.copy()
        q[:, 2] = np.unwrap(q[:, 2])
        native = np.column_stack([np.interp(native_times, timeline, q[:, j]) for j in range(3)])
        native[:, 2] = np.arctan2(np.sin(native[:, 2]), np.cos(native[:, 2]))
        actual[:, 2] = np.arctan2(np.sin(actual[:, 2]), np.cos(actual[:, 2]))
        native[4:40:5] = actual[2::2]
        rows.append(action({"head": "probe", "action_seed": -1 - p, "candidate_name": name, "candidate_index": K + p}, native))
    return rows


def load_stages():
    global _MODELS
    models = joblib.load(MODEL)
    if any(not isinstance(models[k], DirectCritic) for k in SOURCE_METHODS):
        raise ValueError("Expected frozen source complete and four-probe DirectCritic selectors")
    _MODELS = {k: models[k] for k in SOURCE_METHODS}


def choose_one(work):
    started = monotonic()
    case, sha = work
    native_file = token_path("predictions", case)
    data = native_receipt(case, sha)
    seen_file = token_path("perception", case)
    observed = read(seen_file)
    if (observed["manifest_sha256"] != sha or observed["token"] != data["token"] or observed["session"] != data["session"]
            or observed["selected_timestamps_us"] != data["observation"]["camera_timestamps_us"]):
        raise ValueError("The two causal feature streams refer to different raw inputs")
    targets = generated_targets(data["actions"])
    static = np.asarray(observed["static12"], dtype=float)
    ego = np.r_[np.zeros(3), max(0., static[0]), static[1]]
    paths = np.asarray([rollout_ego(ego, controls_for_native(r["native_trajectory"], ego, 4.0))[:, :3] for r in targets])
    if static.shape != (12,) or paths.shape != (7, 17, 3) or not np.isfinite(paths).all():
        raise ValueError("A physical ranking input is out of its source schema")
    support = np.asarray(observed["speed_support_mps"])
    _, distances = geometry(paths, support)
    medoid = int(consensus_cost(np.asarray([r["submitted_trajectory"] for r in targets])).argmin())
    options = {"original_p": 0, "medoid": medoid}
    risks = {}
    for key, critic in _MODELS.items():
        risk = WEIGHTS @ critic.risk(static, paths, support)
        if risk.shape != (7,) or not np.isfinite(risk).all():
            raise ValueError("Frozen source risk is not finite or has a different action layout")
        selected = int(np.argmax((1 - risk) * distances))
        options[key + "_all"] = selected
        options[key + "_front"] = selected if observed["physical_applicability"] else medoid
        risks[key] = risk.tolist()
    row = {"manifest_sha256": sha, "token": data["token"], "session": data["session"], "prediction_sha256": digest(native_file),
           "perception_sha256": digest(seen_file), "actions": targets + control_probes(ego), "physical_applicability": observed["physical_applicability"],
           "tracked_local_17": paths.tolist(), "tracked_path_distance_m": distances.tolist(), "choices": options, "candidate_contact_risk": risks,
           "seconds": monotonic() - started}
    write_local(token_path("choices", case), row)
    return row["token"], row["seconds"]


def choose(limit, follow, workers):
    sha = verify_registration()["manifest_sha256"]
    roster = read(MANIFEST)["cases"]
    cases = roster[:limit]
    done = {}
    with stage_lock("choices"), ProcessPoolExecutor(max_workers=workers, initializer=load_stages) as runner:
        while True:
            ready = []
            for case in cases:
                target = token_path("choices", case)
                token = case["query"]["token"]
                if token in done:
                    continue
                if target.is_file():
                    r = read(target)
                    if (r["manifest_sha256"] != sha or r["prediction_sha256"] != digest(token_path("predictions", case))
                            or r["perception_sha256"] != digest(token_path("perception", case))):
                        raise ValueError("Previously derived risk choices changed")
                    done[token] = digest(target)
                elif all(token_path(f, case).is_file() for f in ("predictions", "perception")):
                    ready.append((case, sha))
            for token, seconds in runner.map(choose_one, ready):
                done[token] = digest(OUT / "choices" / (token + ".json"))
                print(f"Frozen risk choices {len(done)}/{len(cases)} {token} {seconds:.2f}s", flush=True)
            if len(done) == len(cases) or not follow:
                break
            sleep(5)
        if len(done) == len(roster):
            write_local(OUT / "choices-lock.json", {"manifest_sha256": sha, "registration_sha256": digest(REGISTRATION),
                        "cases": len(done), "choices_sha256": done, "official_scores_opened": False, "physically_selected_target_labels_opened": False})
    print(f"Risk selector coverage {len(done)}/{len(roster)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "perception", "inference", "choose"))
    p.add_argument("--limit", type=int)
    p.add_argument("--follow", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.stage == "register":
        register()
    elif a.stage == "perception":
        perception(a.limit)
    elif a.stage == "inference":
        infer(a.limit)
    else:
        choose(a.limit, a.follow, a.workers)


if __name__ == "__main__":
    main()
