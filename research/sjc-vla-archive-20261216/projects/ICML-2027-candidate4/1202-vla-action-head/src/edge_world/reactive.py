"""Evaluate each TRAIN teacher separately with the official IDM traffic policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
import multiprocessing
from pathlib import Path
import sys
from time import monotonic

import numpy as np

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / "src"))
import score_policies
from score_pack import read
from score_navsim import BINDING, load_cohort


def run(job):
    token, path, poses, verify = job
    payload = lzma.decompress(read(path))
    result, _, _, _ = score_policies.reactive(payload, poses)
    if verify:
        reversed_scores, _, _, _ = score_policies.reactive(payload, poses[::-1])
        error = float(np.max(np.abs(reversed_scores[::-1] - result)))
        if error > 1e-7:
            raise ValueError(f"Reactive return depends on policy order for {token}: {error}")
    else:
        error = None
    return result, error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--world", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    kind = "smoke" if args.smoke else "fit"
    scope = kind + ("-world-menu" if args.world else "-prior")
    base = TASK / "runtime/edge-world-teacher/native" / scope
    dest = TASK / "runtime/edge-world-teacher/reactive" / scope
    dest.mkdir(parents=True, exist_ok=True)
    world = load_cohort(BINDING.read_bytes(), "TRAIN")
    with np.load(base / "commands.npz", allow_pickle=False) as z:
        total = len(z["tokens"])
        rows = np.arange(total) if args.smoke else np.arange(0, total, 10)
        if not args.smoke and len(rows) != 512:
            raise ValueError("Expected every tenth row of the preregistered source FIT pool")
        tokens = z["tokens"][rows]
        n = 5 if args.world else 3
        names = z["candidate_ids"][0, :n].tolist()
        actions = z["poses"][rows, :n]
    start = monotonic()
    score_policies.initialize(dest, "navhard")
    traffic = type(score_policies.settings[3]).__name__
    if "IDM" not in traffic:
        raise ValueError(f"Expected official reactive IDM traffic, got {traffic}")
    jobs = [(t, Path(world[t]["cache_v2"]), p, i < 4) for i, (t, p) in enumerate(zip(tokens, actions, strict=True))]
    if args.workers == 1:
        result = list(map(run, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as executor:
            result = list(executor.map(run, jobs, chunksize=2))
    scores, errors = zip(*result, strict=True)
    scores = np.stack(scores)
    scalar = score_policies.V2_METRICS.index("score_no_ec")
    if scores.shape != (len(tokens), n, len(score_policies.V2_METRICS)) or not np.isfinite(scores).all():
        raise ValueError("Missing or invalid native reactive teacher results")
    f = dest / "per-scene.npz"
    np.savez(f, tokens=tokens, metrics=scores, names=np.asarray(names))
    r = {"status": "TRAIN_SINGLE_SCENE_IDM_FEEDBACK", "scope": scope, "scenes": len(tokens), "arms": names,
         "score_no_ec_pp": dict(zip(names, (scores[..., scalar].mean(0) * 100).tolist(), strict=True)),
         "traffic_class": traffic, "policy_order_max_error": max(e for e in errors if e is not None),
         "seconds": monotonic() - start, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "results_sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "two_stage": False}
    (dest / "complete.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r)


if __name__ == "__main__":
    main()
