"""Lock TUNE choices from observations and native candidates, before reading PDMS."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from pathlib import Path
from time import monotonic, sleep

import joblib
import numpy as np

from motion_clearance import DirectCritic, geometry
from navsim_native_bank import K, MANIFEST, ROOT, consensus_cost
from navsim_native_bank_score import load_predictions
from navsim_motion_clearance_choices import SPEED_OFFSETS, WEIGHTS
from qwen_cohort import PILOT, digest, read, write_local
from world_pair_physics import controls_for_native, rollout_ego

MODEL = PILOT / "results/motion-certificate-student/models/all/dev.joblib"
TRAINING = PILOT / "results/motion-certificate-student/training-audit.json"
PROTOCOL = ROOT / "preregistration.json"
PRIMARY = "complete_front"
SOURCE_METHODS = ("four", "free", "active_access", "active_expanded", "complete", *(f"random{i}" for i in range(8)))

_MODELS = None


def preregister():
    src = Path(__file__).parent
    sources = [Path(__file__), MODEL, MODEL.with_suffix(".json"), TRAINING, MANIFEST,
               src / "navsim_native_bank.py", src / "navsim_native_bank_score.py", src / "navsim_native_bank_infer.py",
               src / "navsim_native_bank_perception.py", src / "navsim_native_bank_eval.py", src / "qwen_runtime.py",
               src / "world_pair_physics.py",
               src / "navsim_motion_clearance_choices.py", src / "motion_clearance.py", src / "motion_price.py"]
    if set(read(MODEL.with_suffix(".json"))["methods"]) != set(SOURCE_METHODS) or digest(MODEL) != read(MODEL.with_suffix(".json"))["sha256"]:
        raise ValueError("Frozen source critic artifact differs from its training metadata")
    protocol = {"manifest_sha256": digest(MANIFEST), "input_split": "NAVSIM v1.1 official TUNE",
                "primary": "complete_front_PDMS_minus_medoid_PDMS", "primary_method": PRIMARY,
                "population": "all frozen 160 scenes, full date/vehicle session clustered",
                "head": "rl", "candidate_count": K, "history": "four real causal camera exposures per view",
                "vlm_turn": "one native greedy reasoning turn, same expert KV for all sixteen actions",
                "candidate_generation": "K=16 native batched expert call, independently frozen seeds and actual noise hashes",
                "score_mode": "NAVSIM v1.1 official singleton per candidate, scores reported on 0–100",
                "comparisons": ["first_seed", "medoid", "ego_short_kinematic", "oracle", *[
                    name + suffix for name in SOURCE_METHODS for suffix in ("_front", "_all")]],
                "tie_break": "lowest candidate ordinal at equal method criterion",
                "medoid": "minimize mean Euclidean XY distance averaged over all K candidates and the eight 2 Hz PDMS poses",
                "ego_short_kinematic": "straight line; observed current speed (clamped nonnegative), acceleration equal to midpoint of focal measured acceleration and 0.5 s backward speed differencing; integrate until stop; compare eight points to candidates",
                "source_objective": "maximize 17-point executed distance multiplied by one minus learned expected local contact risk",
                "feature_paths": "same HUGSIM corrected-heading iLQR and 4 Hz bicycle tracking, four seconds, local ego XY/yaw 17 poses; raw candidates alone go to NAVSIM official scoring",
                "central_domain": "observed SSDLite central vehicle detected and 3.75 <= estimated width-depth <= 35 m; otherwise use medoid",
                "speed_observer": "source-compatible single-video template quadratic, SSDLite quadratic fallback, else ego speed",
                "speed_offsets_mps": SPEED_OFFSETS.tolist(), "speed_weights": WEIGHTS.tolist(), "speed_clip_mps": [0, 30],
                "bootstrap": {"draws": 4000, "seed": 60325, "cluster": "full date/vehicle session", "unit_of_estimand": "scene"},
                "no_external_pdms_read_in_choices": True, "no_external_fit": True,
                "source_sha256": {str(p): digest(p) for p in sources}}
    if PROTOCOL.exists():
        if read(PROTOCOL) != protocol:
            raise ValueError("Ranking registration differs from the established protocol")
    else:
        write_local(PROTOCOL, protocol)
    print(f"Registered {len(protocol['comparisons'])} selectors and references; primary complete_front minus medoid.", flush=True)


def verify_protocol():
    spec = read(PROTOCOL)
    for path, expected in spec["source_sha256"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Registered source differs: {path}")
    return spec


def load_models():
    global _MODELS
    _MODELS = joblib.load(MODEL)
    if set(_MODELS) != set(SOURCE_METHODS) or any(not isinstance(v, DirectCritic) for v in _MODELS.values()):
        raise ValueError("Model bank does not contain the registered critics")


def kinematic_cost(submitted, static):
    speed, accel, past_speed = static[[0, 2, 3]]
    speed = max(0.0, speed)
    a = 0.5 * (accel + (speed - past_speed) / 0.5)
    times = np.arange(1, 9) * 0.5
    moving = np.minimum(times, speed / -a) if a < 0 else times
    x = speed * moving + 0.5 * a * moving**2
    return np.linalg.norm(submitted[:, :, :2] - np.column_stack((x, np.zeros_like(x))), axis=-1).mean(1)


def choose(case):
    manifest_sha = digest(MANIFEST)
    token = case["query"]["token"]
    prediction, actions = load_predictions(ROOT / "predictions", case, manifest_sha)
    observed = ROOT / "perception" / f"{token}.json"
    perception = read(observed)
    raw = read(prediction)
    if (perception["manifest_sha256"] != manifest_sha or perception["session"] != case["session"]
            or perception["token"] != token or perception["selected_timestamps_us"] != raw["observation"]["camera_timestamps_us"]
            or perception["published_timestamps_us"] != raw["observation"]["published_timestamps_us"]):
        raise ValueError(f"Different physical record for RGB and native action prediction at {token}")
    start = monotonic()
    static = np.asarray(perception["static12"], dtype=float)
    paths = np.asarray([a["native_trajectory"] for a in actions], dtype=np.float32)
    submitted = np.asarray([a["submitted_trajectory"] for a in actions], dtype=np.float32)
    if static.shape != (12,) or paths.shape != (K, 50, 3) or not np.array_equal(submitted, paths[:, 4:40:5]):
        raise ValueError(f"Malformed candidate/scene feature layout at {token}")
    initial = np.r_[np.zeros(3), max(0.0, static[0]), static[1]]
    controls = np.asarray([controls_for_native(path, initial, 4) for path in paths])
    tracked = np.asarray([rollout_ego(initial, command)[:, :3] for command in controls])
    if controls.shape != (K, 16, 2) or tracked.shape != (K, 17, 3) or not np.isfinite(tracked).all():
        raise RuntimeError(f"Incomplete trajectory tracking at {token}")
    support = np.asarray(perception["speed_support_mps"])
    _, distance = geometry(tracked, support)
    medoid = int(consensus_cost(submitted).argmin())
    choices = {"first_seed": 0, "medoid": medoid, "ego_short_kinematic": int(kinematic_cost(submitted, static).argmin())}
    seen = bool(perception["physical_applicability"])
    action_risk = {}
    for key in SOURCE_METHODS:
        risk = WEIGHTS @ _MODELS[key].risk(static, tracked, support)
        if risk.shape != (K,) or not np.isfinite(risk).all():
            raise ValueError(f"Malformed risk readout for {key}/{token}")
        best = int(np.argmax((1.0 - risk) * distance))
        choices[f"{key}_all"] = best
        choices[f"{key}_front"] = best if seen else medoid
        action_risk[key] = risk.tolist()
    result = {"token": token, "session": case["session"], "manifest_sha256": manifest_sha,
              "prediction_sha256": digest(prediction), "perception_sha256": digest(observed), "static12": static.tolist(),
              "speed_support_mps": support.tolist(), "speed_observed_mps": perception["front_speed_mps"],
              "speed_method": perception["speed_method"], "physical_applicability": seen,
              "choices": choices, "risk": action_risk, "tracked_local_17": tracked.tolist(),
              "controls_16": controls.tolist(), "tracked_distance_m": distance.tolist(), "elapsed_s": monotonic() - start}
    write_local(ROOT / "choices" / f"{token}.json", result)
    return token, result["elapsed_s"]


def derive_choices(args):
    verify_protocol()
    manifest = read(MANIFEST)
    cases = manifest["cases"][:args.limit]
    wanted = {case["query"]["token"]: case for case in cases}
    with (ROOT / "choices.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = set()
        started = monotonic()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=load_models) as pool:
            while True:
                pending = []
                for token, case in wanted.items():
                    if token in done:
                        continue
                    row = ROOT / "choices" / f"{token}.json"
                    if row.is_file():
                        evidence = read(row)
                        if (evidence["prediction_sha256"] != digest(ROOT / "predictions" / f"{token}.json")
                                or evidence["perception_sha256"] != digest(ROOT / "perception" / f"{token}.json")):
                            raise ValueError(f"Previously locked choices changed at {token}")
                        done.add(token)
                    elif all((ROOT / folder / f"{token}.json").is_file() for folder in ("perception", "predictions")):
                        pending.append(case)
                for token, elapsed in pool.map(choose, pending):
                    done.add(token)
                    print(f"Frozen CPU ranking {len(done)}/{len(wanted)} {token} tracking {elapsed:.2f}s", flush=True)
                if len(done) == len(wanted) or not args.follow:
                    break
                sleep(5)
        if len(done) == manifest["n"] == len(wanted):
            rows = {token: digest(ROOT / "choices" / f"{token}.json") for token in wanted}
            write_local(ROOT / "choices-lock.json", {"manifest_sha256": digest(MANIFEST), "preregistration_sha256": digest(PROTOCOL),
                        "official_scores_read": False, "choices_sha256": rows, "elapsed_s": monotonic() - started})
        print(f"Ranking coverage {len(done)}/{len(wanted)}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preregister", "choose"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    preregister() if args.stage == "preregister" else derive_choices(args)
