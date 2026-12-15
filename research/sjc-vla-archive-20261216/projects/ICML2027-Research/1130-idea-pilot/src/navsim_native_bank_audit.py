"""Verify fixed-case native and official component receipts after the choice lock."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from navsim_native_bank import K, MANIFEST, ROOT
from navsim_native_bank_rank import PROTOCOL, verify_protocol
from qwen_cohort import digest, read, write_local


COMPONENTS = ("score", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
              "time_to_collision_within_bound", "comfort", "driving_direction_compliance")


def timing(values):
    values = np.asarray(values)
    return {"median": float(np.median(values)), "p90": float(np.quantile(values, .9)), "max": float(values.max())}


def main():
    verify_protocol()
    manifest_sha = digest(MANIFEST)
    cases = read(MANIFEST)["cases"]
    n = len(cases)
    tokens = [case["query"]["token"] for case in cases]
    sessions = [case["session"] for case in cases]
    seeds = np.asarray([case["action_seeds"] for case in cases], dtype=np.uint32)
    choice_lock = ROOT / "choices-lock.json"
    lock = read(choice_lock)
    if (lock["official_scores_read"] or lock["manifest_sha256"] != manifest_sha
            or lock["preregistration_sha256"] != digest(PROTOCOL) or set(lock["choices_sha256"]) != set(tokens)):
        raise ValueError("Official component audit requires the full score-blind choice lock")
    coverage = read(ROOT / "tune-coverage.json")
    summary = read(ROOT / "summary.json")
    if (coverage["complete"] != n or coverage["expected"] != n
            or summary["denominator"] != n or summary["choices_lock_sha256"] != digest(choice_lock)):
        raise ValueError("Primary score readout has not accepted the fixed cohort")
    scores = np.empty((n, K, len(COMPONENTS)), dtype=np.float64)
    gpu, ranking, official = [], [], []
    exposure_counts = []
    for i, token in enumerate(tokens):
        pred_file = ROOT / "predictions" / f"{token}.json"
        score_file = ROOT / "scores" / f"{token}.json"
        rank_file = ROOT / "choices" / f"{token}.json"
        line = coverage["cases"][i]
        if (line["token"], line["prediction_sha256"], line["score_sha256"], lock["choices_sha256"][token]) != (
                token, digest(pred_file), digest(score_file), digest(rank_file)):
            raise ValueError(f"Candidate, choice or official score receipt changed at {token}")
        pred, score, rank = read(pred_file), read(score_file), read(rank_file)
        gpu.append(pred["timing"])
        ranking.append(rank["elapsed_s"])
        official.append(score["scoring_seconds"])
        exposure_counts.append(len(set(pred["observation"]["camera_timestamps_us"])))
        actions = pred["actions"]
        labels = score["scores"]
        if len(labels) != K or score["manifest_sha256"] != manifest_sha or score["source_sha256"] != line["prediction_sha256"]:
            raise ValueError(f"Official receipt diverged from predictions at {token}")
        for j, (native, label) in enumerate(zip(actions, labels, strict=True)):
            if (label["token"], label["candidate_index"], label["seed"], label["expert_noise_sha256"]) != (
                    token, j, seeds[i, j], native["expert_noise_sha256"]):
                raise ValueError(f"Component attribution diverged at {token}/{j}")
            scores[i, j] = [label[name] for name in COMPONENTS]
    with np.load(ROOT / "tune-bank.npz", allow_pickle=False) as bank:
        if not np.array_equal(scores[:, :, 0], bank["scores_0_1"]):
            raise ValueError("Official score components and total bank disagree")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Official PDMS component out of [0,1]")
    component_file = ROOT / "official-components.npz"
    with NamedTemporaryFile(mode="wb", dir=ROOT, delete=False) as temporary:
        try:
            np.savez_compressed(temporary, token=np.asarray(tokens), session=np.asarray(sessions), action_seed=seeds,
                                metric=np.asarray(COMPONENTS), values_0_1=scores)
            temporary.flush()
            Path(temporary.name).replace(component_file)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    write_local(ROOT / "acceptance.json", {"status": "accepted", "scenes": n, "drives": len(set(sessions)),
                "candidate_count": n * K, "shape": list(scores.shape), "component_scale": [0, 1],
                "complete_rows": n, "per_scene_gpu": {key: timing([row[key] for row in gpu]) for key in gpu[0]},
                "per_scene_cpu_ranking_s": timing(ranking), "per_scene_cpu_official_s": timing(official),
                "distinct_camera_exposures": {token: count for token, count in zip(tokens, exposure_counts) if count != 4},
                "artifacts_sha256": {file: digest(ROOT / file) for file in ("tune-inputs.json", "preregistration.json",
                    "choices-lock.json", "tune-coverage.json", "tune-bank.npz", "summary.json", "official-components.npz")}})
    print(f"Audited {n * K} candidates including all {len(COMPONENTS)} official metrics.", flush=True)


if __name__ == "__main__":
    main()
