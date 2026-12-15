"""Bind teacher scores and semantic proposal slots to train-only Edge observations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

TASK = Path(__file__).resolve().parents[2]
WORLD = TASK / "runtime/edge-world-teacher"
ROOT = TASK / "runtime/edge-proposal-transfer"
STUDENT = TASK / "runtime/edge_student"
METHODS = ("winner", "set-teacher", "set-native", "single-world")
SEEDS = (271011, 271012)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(p, j):
    temp = p.with_suffix(".pending")
    temp.write_text(json.dumps(j, indent=2, allow_nan=False) + "\n")
    temp.replace(p)


def native_smoke():
    root = ROOT / "smoke-labels"
    root.mkdir(exist_ok=True, parents=True)
    with np.load(WORLD / "smoke-cuda-b1/teacher.npz", allow_pickle=False) as z:
        tokens, poses = z["tokens"].astype(str), z["proposals"]
    ids = np.tile([f"world-slot-{j:02}" for j in range(64)], (len(tokens), 1))
    path = root / "commands.npz"
    if not path.exists():
        np.savez(path, tokens=tokens, candidate_ids=ids, poses=poses)
    for version in ("v1", "v2"):
        if not (root / version / "complete.json").exists():
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            subprocess.run([sys.executable, "-B", str(TASK / "src/score_candidates.py"), "--protocol", version,
                            "--split", "TRAIN", "--input", str(path), "--output", str(root / version),
                            "--workers", "2", "--batch-size", "64", "--verify-per-scene", "2"], check=True, env=env)
    return root


def teacher_values(logits):
    prob = np.exp(-np.logaddexp(0., -logits.astype(np.float64)))
    nc, dac, direction, ttc, ep, comfort = prob.transpose(2, 0, 1)
    result = []
    for a, b, c, d, e, f in ((1, 1, 0, 5, 5, 2), (10, 13, 6, 14, 15, 2.1)):
        result.append(nc**a * dac**b * direction**c * (d * ttc + e * ep + f * comfort) / (d + e + f))
    return np.stack(result, -1).astype(np.float32)


def bind(smoke):
    if smoke:
        source, signed = WORLD / "smoke-cuda-b1", native_smoke()
        tokens = read(source / "complete.json")["tokens"]
        world_sha = read(source / "complete.json")["actual_array_sha256"]
    else:
        source, signed = WORLD / "exports/priority-fit", WORLD / "native/fit-world-menu"
        tokens = read(TASK / "runtime/edge-priority-panel/fit.json")
        world_sha = read(source / "complete.json")["teacher_npz_sha256"]
        qualification = read(WORLD / "author-selection/priority-fit/native-summary.json")
        gates = [qualification["protocols"][v]["qualifies"] for v in ("v1", "v2")]
        if not any(gates):
            raise ValueError("The registered new-teacher value gate did not pass")
    if sha(source / "teacher.npz") != world_sha:
        raise ValueError("Teacher release outputs changed")
    with np.load(source / "teacher.npz", allow_pickle=False) as z:
        order = {t: i for i, t in enumerate(z["tokens"].astype(str))}
        if set(order) != set(tokens) or len(order) != len(tokens):
            raise ValueError("Invalid teacher FIT coverage")
        ids = np.array([order[t] for t in tokens])
        teacher = z["proposals"][ids].astype(np.float32)
        estimated = teacher_values(z["logits"][ids])
    canonical = WORLD / "author-selection" / source.name
    selector = read(canonical / "complete.json")
    if (selector["raw_npz_sha256"] != world_sha or selector["weights"][1] != [10, 13, 6, 14, 15, 2.1]
            or selector["selected_sha256"] != sha(canonical / "selected.npz")):
        raise ValueError("Missing verified author 2.1 single-frame selection")
    with np.load(canonical / "selected.npz") as z:
        if not np.array_equal(z["tokens"][ids], tokens):
            raise ValueError("Published selection order differs from teacher proposal order")
        top = z["selected"][ids].astype(np.int64)
    if np.max(estimated.max(axis=1) - np.take_along_axis(estimated, top[:, None, :], axis=1)[:, 0]) > 2e-6:
        raise ValueError("Published decision/value disagreement")
    actual, receipts = [], {}
    for version, metric in (("v1", "score"), ("v2", "score_no_ec")):
        native = signed / version
        rec = read(native / "complete.json")
        identity = np.load(native / "tokens.npy").astype(str).tolist()
        names = np.load(native / "candidate_ids.npy")
        if identity != tokens or sha(native / "metrics.npy") != rec["files_sha256"]["metrics.npy"]:
            raise ValueError("Native proposal labels changed")
        idx = names[0].tolist().index("world-slot-00")
        expected = np.tile([f"world-slot-{j:02}" for j in range(64)], (len(tokens), 1))
        if not np.array_equal(names[:, idx:], expected):
            raise ValueError("Native action slots do not match released ordering")
        measured = np.load(native / "metrics.npy", mmap_mode="r")[:, idx:, rec["metric_names"].index(metric)]
        actual.append(np.asarray(measured, np.float32))
        receipts[version] = sha(native / "complete.json")
    dest = ROOT / ("smoke-labels" if smoke else "fit-labels")
    dest.mkdir(exist_ok=True, parents=True)
    file = dest / "supervision.npz"
    np.savez(file, tokens=np.asarray(tokens), proposals=teacher, selected=top,
             teacher_value=estimated, native_value=np.stack(actual, -1))
    write(dest / "labels.json", {"status": "VERIFIED_CAUSAL_TEACHER_AND_NATIVE_FIT_LABELS", "rows": len(tokens),
          "smoke": smoke, "teacher_source_sha256": world_sha, "author_selector_sha256": sha(canonical / "complete.json"),
          "native_receipts_sha256": receipts, "labels_sha256": sha(file)})
    print(dest, len(tokens), flush=True)


def observation_dir(bone, role):
    prefix = "confirm-v1" if role == "confirm" else "priority-pack-v1"
    return STUDENT / prefix / bone / role


def observations(bone, role, tokens, device):
    import torch
    folder = observation_dir(bone, role)
    original = np.load(folder / "token.npy").astype(str)
    desired = np.asarray(tokens)
    order = None
    if not np.array_equal(original, desired):
        positions = {t: i for i, t in enumerate(original)}
        order = np.array([positions[t] for t in tokens])
    batch = {}
    for name in ("z", "query", "aux"):
        mmap = np.load(folder / f"{name}.npy", mmap_mode="c")
        selected = mmap if order is None else mmap[order]
        data = torch.from_numpy(selected)
        if name != "aux":
            data = data.view(torch.bfloat16)
        batch[name] = data.to(device)
    return batch


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    bind(p.parse_args().smoke)
