"""Native singleton-equivalent evaluation of genuine source teacher trajectories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np

TASK = Path(__file__).resolve().parents[2]
BASE = TASK / "runtime/edge-world-teacher"


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def prepare(args, output):
    frozen = TASK / "runtime/edge-teacher-source" / args.cohort
    with np.load(frozen / "trajectories.npz") as z:
        tokens, original = z["tokens"], z["poses"]
    if sha(frozen / "trajectories.npz") != read(frozen / "inputs.json")["trajectories_sha256"]:
        raise ValueError("The original pair of source labels changed")
    names = ["demo", "drivor-v1"]
    poses = [original[:, 0], original[:, 1]]
    provenance = {"base": sha(frozen / "inputs.json")}
    rule = BASE / "pdm" / args.cohort
    receipt = read(rule / "complete.json")
    if sha(rule / "plans.npz") != receipt["output_sha256"]:
        raise ValueError("PDM-Closed reference file changed")
    with np.load(rule / "plans.npz") as z:
        if not np.array_equal(z["tokens"], tokens):
            raise ValueError("PDM and logged FIT tokens differ")
        poses.append(z["poses"])
        names.append("pdm-closed")
    provenance["pdm"] = sha(rule / "complete.json")
    if args.world_root:
        fn = args.world_root / "teacher.npz"
        auth = read(args.world_root / "complete.json")
        if sha(fn) != auth["teacher_npz_sha256"]:
            raise ValueError("Public World4Scorer teacher bytes changed")
        with np.load(fn) as z:
            source_tokens = z["tokens"].astype(str)
            if len(set(source_tokens)) != len(source_tokens) or set(source_tokens) != set(tokens):
                raise ValueError("Mismatched World4Scorer source TRAIN roster")
            index = {key: i for i, key in enumerate(source_tokens)}
            rows = np.array([index[t] for t in tokens])
            menu = z["proposals"][rows]
            ids = z["selected"][rows]
            for col, key in enumerate(("world-v1", "world-v2")):
                poses.append(menu[np.arange(len(rows)), ids[:, col]])
                names.append(key)
            if args.menu:
                poses.extend(menu[:, j] for j in range(64))
                names += [f"world-slot-{j:02}" for j in range(64)]
        provenance["world"] = sha(args.world_root / "complete.json")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "commands.npz"
    np.savez(path, tokens=tokens, candidate_ids=np.tile(names, (len(tokens), 1)), poses=np.stack(poses, 1))
    (output / "inputs.json").write_text(json.dumps({"names": names, "rows": len(tokens), "source_sha256": provenance,
               "commands_sha256": sha(path), "fit": args.cohort}, indent=2) + "\n")


def statistics(output, version):
    sys.path.insert(0, str(TASK / "src/edge_teacher"))
    from features import read_metadata
    native = output / version
    info = read(output / "inputs.json")
    receipt = read(native / "complete.json")
    if receipt["input_sha256"] != info["commands_sha256"] or sha(native / "metrics.npy") != receipt["files_sha256"]["metrics.npy"]:
        raise ValueError("Teacher/native score array identity mismatch")
    tokens = np.load(native / "tokens.npy")
    names = np.load(native / "candidate_ids.npy")
    if not np.array_equal(names, np.tile(info["names"], (len(tokens), 1))):
        raise ValueError("Action identity mismatch")
    scalar = "score" if version == "v1" else "score_no_ec"
    array = np.load(native / "metrics.npy", mmap_mode="r")[:, :, receipt["metric_names"].index(scalar)] * 100
    lookup = {n: array[:, i] for i, n in enumerate(info["names"]) if not n.startswith("world-slot-")}
    if "world-slot-00" in info["names"]:
        values = array[:, info["names"].index("world-slot-00"):]
        lookup["within-world64-oracle"] = values.max(-1)
    sessions = read_metadata("TRAIN", tokens, ["session"])["session"]
    groups, ix, counts = np.unique(sessions, return_inverse=True, return_counts=True)
    draws = np.random.default_rng(271004).integers(0, len(groups), (10000, len(groups)))
    stats = {}
    for name, a in lookup.items():
        pairs = {}
        for base in ("demo", "drivor-v1"):
            d = a - lookup[base]
            sums = np.bincount(ix, weights=d, minlength=len(counts))
            lo, hi = np.quantile(sums[draws].sum(1) / counts[draws].sum(1), [.025, .975])
            pairs[base] = {"mean_pp": float(d.mean()), "recording_ci95": [float(lo), float(hi)],
                           "passes": bool(d.mean() >= .3 and lo > 0)}
        stats[name] = {"native_pp": float(a.mean()), "against": pairs}
    result = {"status": "NATIVE_TRAIN_SOURCE_COMPARISON", "version": version, "scalar": scalar, "rows": len(tokens),
              "recordings": len(groups), "arms": stats, "parity": receipt["max_error_by_metric"],
              "source_receipt": sha(native / "complete.json")}
    if "world-v1" in stats:
        result["registered_world_gate"] = any(v["passes"] for v in stats["world-" + version]["against"].values())
    (output / (version + "-summary.json")).write_text(json.dumps(result, indent=2) + "\n")
    print({k: round(v["native_pp"], 4) for k, v in stats.items()}, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "v1", "v2"])
    p.add_argument("--cohort", choices=["smoke", "fit", "full-fit"], default="fit")
    p.add_argument("--world-root", type=Path)
    p.add_argument("--menu", action="store_true")
    p.add_argument("--workers", type=int, default=34)
    a = p.parse_args()
    if a.menu and not a.world_root:
        p.error("The native menu requires the full World4Scorer proposal dump")
    target = BASE / "native" / (a.cohort + ("-world-menu" if a.menu else "-world" if a.world_root else "-prior"))
    if a.action == "prepare":
        prepare(a, target)
        return
    info = read(target / "inputs.json")
    if sha(target / "commands.npz") != info["commands_sha256"]:
        raise ValueError("Registered source actions have changed before replay")
    if not (target / a.action / "complete.json").is_file():
        staging = target / (a.action + "-" + uuid4().hex)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run([sys.executable, "-B", str(TASK / "src/score_candidates.py"), "--protocol", a.action,
                        "--split", "TRAIN", "--input", str(target / "commands.npz"), "--output", str(staging),
                        "--workers", str(a.workers), "--batch-size", "64", "--verify-per-scene", "2"], check=True, env=env)
        staging.rename(target / a.action)
    statistics(target, a.action)


if __name__ == "__main__":
    main()
