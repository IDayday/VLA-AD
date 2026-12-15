"""Pipeline true native proposal labels as disjoint full-FIT World4Scorer exports arrive."""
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
WORLD = TASK / "runtime/edge-world-teacher"
ROOT = WORLD / "full-native"
NAMES = [f"world-slot-{j:02}" for j in range(64)]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p, content):
    temp = p.with_name("." + p.name + "-" + uuid4().hex)
    temp.write_text(json.dumps(content, indent=2) + "\n")
    temp.replace(p)


def prepare(part):
    source = WORLD / f"exports/full-fit-part-{part}"
    out = ROOT / f"part-{part}"
    out.mkdir(parents=True, exist_ok=True)
    receipt = read(source / "complete.json")
    if receipt["teacher_npz_sha256"] != sha(source / "teacher.npz"):
        raise ValueError("Source teacher segment changed")
    rows = [r["token"] for r in read(source / "rows.json")]
    with np.load(source / "teacher.npz") as z:
        tokens, poses = z["tokens"].astype(str), z["proposals"]
    if not np.array_equal(tokens, rows) or len(set(rows)) != len(rows):
        raise ValueError("Teacher stage and proposal order differ")
    shards = []
    for i, idx in enumerate(np.array_split(np.arange(len(rows)), 3)):
        file = out / f"shard-{i}.npz"
        np.savez(file, tokens=tokens[idx], poses=poses[idx], candidate_ids=np.tile(NAMES, (len(idx), 1)))
        shards.append({"index": i, "file": file.name, "rows": len(idx), "sha256": sha(file)})
    write(out / "ready.json", {"part": part, "count": len(rows), "teacher_sha256": receipt["teacher_npz_sha256"], "shards": shards})


def assess(part, shard, version, workers):
    folder = ROOT / f"part-{part}"
    proof = read(folder / "ready.json")["shards"][shard]
    file = folder / proof["file"]
    if sha(file) != proof["sha256"]:
        raise ValueError("Training command batch changed")
    dest = folder / f"{version}-{shard}"
    if (dest / "complete.json").exists():
        if read(dest / "complete.json")["input_sha256"] != proof["sha256"]:
            raise ValueError("Existing native result used different actions")
        return
    temp = folder / (dest.name + "-" + uuid4().hex)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", str(TASK / "src/score_candidates.py"), "--protocol", version, "--split", "TRAIN",
                    "--input", str(file), "--output", str(temp), "--batch-size", "64", "--workers", str(workers),
                    "--verify-per-scene", "1"], env=env, check=True)
    temp.rename(dest)


def merge(version):
    world = TASK / "runtime/edge-teacher-source/full-fit/trajectories.npz"
    with np.load(world) as z:
        tokens = np.sort(z["tokens"].astype(str))
    if len(tokens) != 72075 or len(set(tokens)) != len(tokens):
        raise ValueError("Full FIT source roster changed")
    seen = np.zeros(len(tokens), bool)
    result = np.empty((len(tokens), 64), np.float32)
    sources = {}
    folders = [WORLD / "native/fit-world-menu" / version] + [
        ROOT / f"part-{p}" / f"{version}-{s}" for p in (1, 2, 3) for s in (0, 1, 2)]
    for folder in folders:
        receipt = read(folder / "complete.json")
        ix = np.load(folder / "tokens.npy").astype(str)
        field = receipt["metric_names"].index("score" if version == "v1" else "score_no_ec")
        ids = np.load(folder / "candidate_ids.npy")
        offset = ids[0].tolist().index("world-slot-00")
        rows = np.searchsorted(tokens, ix)
        if (receipt["protocol"] != version or receipt["split"] != "TRAIN" or not np.array_equal(tokens[rows], ix)
                or seen[rows].any() or len(np.unique(ix)) != len(ix) or not np.array_equal(ids[:, offset:], np.tile(NAMES, (len(ix), 1)))
                or sha(folder / "metrics.npy") != receipt["files_sha256"]["metrics.npy"]):
            raise ValueError(f"Invalid full-FIT native labels at {folder}")
        result[rows] = np.load(folder / "metrics.npy", mmap_mode="r")[:, offset:, field]
        sources[str(folder.relative_to(TASK))] = sha(folder / "complete.json")
        seen[rows] = True
    if not seen.all() or not np.isfinite(result).all():
        raise ValueError("Incomplete full-FIT W4S native supervision")
    ROOT.mkdir(exist_ok=True, parents=True)
    file = ROOT / (version + "-returns.npz")
    np.savez(file, tokens=tokens, values=result)
    write(ROOT / (version + "-complete.json"), {"status": "COMPLETE_FULL_NATIVE_SCORE_SUPERVISION", "protocol": version,
          "scenes": len(tokens), "source_receipts": sources, "native_actions": int(result.size), "sha256": sha(file)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "score", "merge"])
    p.add_argument("--part", type=int, choices=[1, 2, 3])
    p.add_argument("--shard", type=int, choices=[0, 1, 2])
    p.add_argument("--version", choices=["v1", "v2"])
    p.add_argument("--workers", type=int, default=40)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.part)
    elif a.action == "score":
        assess(a.part, a.shard, a.version, a.workers)
    else:
        merge(a.version)
