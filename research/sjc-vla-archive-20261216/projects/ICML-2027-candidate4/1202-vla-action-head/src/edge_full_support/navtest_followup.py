"""Extend the registered full-support controls to both native NAVTEST protocols."""

import argparse
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from calibrate import ROOT, SEEDS, TASK, checkpoint, model_from_weights, read, sha, write
from edge_full_support.evaluate import EVAL, LOCK, locked, selected

sys.path.insert(0, str(TASK / "src/edge_proposals"))
from full_eval import external_observation
from test_pairing import scene_scores


DEST = ROOT / "navtest-refit-followup-v1"
PREVIOUS = EVAL / "TEST"
CONTRACT = TASK / "research/edge-full-support-navtest-followup.md"
NEW = ("soft-teacher", "native-student")
EXISTING = ("original", "native-soft-mix", "teacher-native-soft-mix")
SCENES = 12146


def frozen():
    chosen = locked()
    return {"status": "NAVTEST_REFIT_CONTROLS_LOCKED", "design_sha256": sha(LOCK), "contract_sha256": sha(CONTRACT),
            "previous_native_sha256": {version: sha(PREVIOUS / f"official-{version}/complete.json") for version in ("v1", "v2")},
            "weights": {f"{method}-{seed}": chosen["weights"][f"{method}-{seed}"] for method in NEW + EXISTING for seed in SEEDS}}


@torch.inference_mode()
def export(smoke):
    proof = frozen()
    lock = DEST / "freeze.json"
    if lock.exists() and read(lock) != proof:
        raise ValueError("The follow-up model or comparator source changed")
    if not lock.exists():
        write(lock, proof)
    view, past, binding = external_observation("sft-g2", "TEST")
    if len(view.tokens) != SCENES or len(set(view.tokens)) != SCENES:
        raise ValueError("Expected the full original G2 NAVTEST observation roster")
    which = np.linspace(0, SCENES - 1, 8, dtype=int) if smoke else np.arange(SCENES)
    models = {f"{method}-{seed}": model_from_weights(checkpoint(seed, method), proof["weights"][f"{method}-{seed}"])
              for method in NEW for seed in SEEDS}
    poses = {name: [] for name in models}
    for start in range(0, len(which), 32):
        ids = which[start:start + 32]
        row = view.gather(ids)
        aux = torch.from_numpy(past[ids])
        for name, model in models.items():
            actions, logits = model(row["z"], row["query"], aux)
            poses[name].append(selected(actions, logits).numpy())
    folder = DEST / "smoke" if smoke else DEST
    files = {}
    for name, batches in poses.items():
        plans = np.concatenate(batches)
        if plans.shape != (len(which), 8, 3) or not np.isfinite(plans).all():
            raise ValueError(f"Invalid native trajectory for {name}")
        path = folder / f"{name}.json"
        write(path, dict(zip(view.tokens[which].tolist(), plans.tolist(), strict=True)))
        files[name] = sha(path)
    receipt = {"status": "NAVTEST_REFIT_EXPORT_COMPLETE", "rows": len(which), "predictions": files,
               "binding_sha256": binding, "freeze_sha256": sha(lock)}
    write(folder / "exports.json", receipt)
    return receipt


def score(version, submissions):
    output = DEST / f"official-{version}"
    if not (output / "complete.json").exists():
        with TemporaryDirectory(dir=DEST, prefix=f".{version}-") as tmp:
            directory = os.path.join(tmp, "native")
            arguments = [part for name in submissions for part in ("--predictions", f"{name}={DEST}/{name}.json")]
            subprocess.run([sys.executable, "-B", str(TASK / "src/score_policies.py"), "--split", "TEST", "--protocol", version,
                            "--workers", str(len(os.sched_getaffinity(0))), "--output", directory, *arguments], check=True,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
            os.rename(directory, output)
    return output


def paired(frames, groups):
    keys = (("native-soft-mix", "soft-teacher"), ("soft-teacher", "original"),
            ("native-student", "original"), ("native-student", "soft-teacher"),
            ("native-soft-mix", "teacher-native-soft-mix"), ("teacher-native-soft-mix", "soft-teacher"))
    group_bootstrap = {}
    for name, labels in groups.items():
        unique, ix = np.unique(labels, return_inverse=True)
        draws = np.random.default_rng(270994).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=10000)
        group_bootstrap[name] = (len(unique), ix, draws, draws @ np.bincount(ix))
    compared = {}
    for method, reference in keys:
        delta = np.mean([frames[f"{method}-{s}"]["score"].to_numpy() - frames[f"{reference}-{s}"]["score"].to_numpy()
                         for s in SEEDS], axis=0)
        result = {"delta_points": float(delta.mean()) * 100, "bootstrap": {}}
        for name, (n, ix, draws, denominator) in group_bootstrap.items():
            sample = draws @ np.bincount(ix, weights=delta) * 100 / denominator
            result["bootstrap"][name] = {"groups": n, "interval95": np.quantile(sample, [.025, .975]).tolist()}
        compared[f"{method}_minus_{reference}"] = result
    return {"by_seed_points": {k: float(frame["score"].mean()) * 100 for k, frame in frames.items()}, "comparisons": compared}


def benchmark():
    if not (DEST / "exports.json").is_file():
        export(False)
    proof = frozen()
    path = DEST / "freeze.json"
    ex = read(DEST / "exports.json")
    if proof != read(path) or ex["rows"] != SCENES or ex["freeze_sha256"] != sha(path):
        raise ValueError("Incomplete or changed NAVTEST follow-up binding")
    submissions = ex["predictions"]
    for name, expected in submissions.items():
        if sha(DEST / f"{name}.json") != expected:
            raise ValueError("The same trajectory file must be reused by v1 and v2")
    results, sessions = {}, None
    for version in ("v2", "v1"):
        fresh = score(version, submissions)
        prior = PREVIOUS / f"official-{version}"
        frames, digests = {}, []
        for directory in (fresh, prior):
            receipt_file = directory / "complete.json"
            receipt = read(receipt_file)
            expected_methods = set(NEW if directory == fresh else EXISTING)
            expected = {f"{m}-{s}" for m in expected_methods for s in SEEDS}
            if ((receipt["status"], receipt["split"], receipt["protocol"], receipt["scenes"], receipt["full_split_covered"])
                    != ("complete", "TEST", version, SCENES, True) or set(receipt["models"]) != expected
                    or (directory == fresh and any(receipt["predictions"][k]["sha256"] != submissions[k] for k in expected))
                    or (directory == prior and sha(receipt_file) != proof["previous_native_sha256"][version])):
                raise ValueError("Unverified policy or incomplete native NAVTEST output")
            digests.append(sha(receipt_file))
            frames.update({name: scene_scores(directory, receipt, name) for name in receipt["models"]})
        if version == "v2":
            sessions = next(iter(frames.values()))["log_name"]
        if any(not frame.index.equals(sessions.index) or (version == "v2" and not frame["log_name"].equals(sessions)) for frame in frames.values()):
            raise ValueError("Native policies do not evaluate identical scene and recording identities")
        source = sessions.str.rsplit("_", n=2).str[0]
        if (source.nunique(), sessions.nunique()) != (44, 136):
            raise ValueError("Expected the 44 original recordings and 136 shorter log segments")
        results[version] = {"followup_receipt_sha256": digests[0], "baseline_receipt_sha256": digests[1],
                            **paired(frames, {"source_recordings": source, "log_segments": sessions})}
    result = {"status": "NAVTEST_REFIT_CONTROLS_PAIRED_COMPLETE", "scenes": SCENES, "seeds": SEEDS,
              "original_recordings": 44, "log_segments": 136, "same_trajectory_both_protocols": True,
              "freeze_sha256": sha(path), "protocols": results}
    write(DEST / "complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "benchmark"))
    phase = parser.parse_args().phase
    torch.set_num_threads(2 if phase == "smoke" else 8)
    print(json.dumps(export(True) if phase == "smoke" else benchmark(), sort_keys=True), flush=True)
