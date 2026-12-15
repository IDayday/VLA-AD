"""Bind logged and released teacher actions to the same source TRAIN tokens."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from roster import OUT, TASK

FOLDER = TASK / "runtime/edge-teacher-source"
CORPUS = TASK / "runtime/qwen_backbone_corpus/TRAIN"
TEACHER = TASK / "runtime/extra_teacher_full_inputs"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=["smoke", "fit", "full-fit"])
    args = parser.parse_args()
    binding = json.loads((TEACHER / "input-binding.json").read_text())
    native = TEACHER / "v1.npy"
    if sha(native) != binding["teachers"]["v1"]["plan"]["sha256"] or binding["rows"] != 85813:
        raise ValueError("Native TRAIN teacher predictions changed")
    with np.load(TASK / "runtime/public_planner_teacher/author-project-token-crosswalk.npz") as src:
        mask = (src["project_split"] == "TRAIN") & (src["author_split"] == "train")
        fit_set = set(src["token"][mask].tolist())
    tokens = sorted(fit_set) if args.cohort == "full-fit" else json.loads((OUT / "fit.json").read_text())
    if args.cohort == "smoke":
        tokens = tokens[:4]
    if not set(tokens) <= fit_set:
        raise ValueError("Source group escaped the fit recordings")
    order = np.load(CORPUS / "token.npy", mmap_mode="r")
    indexes = np.searchsorted(order, tokens)
    if not np.array_equal(order[indexes], tokens):
        raise ValueError("Misaligned source teacher tokens")
    demo = np.load(CORPUS / "gt.npy", mmap_mode="r")[indexes]
    target = np.load(native, mmap_mode="r")[indexes]
    poses = np.stack([demo, target], axis=1)
    if poses.shape != (len(tokens), 2, 8, 3) or not np.isfinite(poses).all():
        raise ValueError("Invalid physical command")
    output = FOLDER / args.cohort
    output.mkdir(parents=True, exist_ok=True)
    p = output / "trajectories.npz"
    ids = np.tile(["demo", "drivor-v1"], (len(tokens), 1))
    if p.exists():
        with np.load(p, allow_pickle=False) as old:
            if not all(np.array_equal(old[k], v) for k, v in (("poses", poses), ("tokens", tokens), ("candidate_ids", ids))):
                raise ValueError("Different existing source trajectories")
    else:
        np.savez(p, tokens=np.asarray(tokens), candidate_ids=ids, poses=poses)
    result = {"rows": len(tokens), "native_teacher_sha256": sha(native), "aligned_order_sha256": sha(CORPUS / "token.npy"),
              "demo_sha256": sha(CORPUS / "gt.npy"), "trajectories_sha256": sha(p), "cohort": args.cohort}
    (output / "inputs.json").write_text(json.dumps(result, indent=2) + "\n")
    print(args.cohort, len(tokens), result["trajectories_sha256"])


if __name__ == "__main__":
    main()
