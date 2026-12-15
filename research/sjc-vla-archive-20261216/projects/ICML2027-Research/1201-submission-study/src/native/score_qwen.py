"""Official single-trajectory NAVSIM score, with input and action provenance receipts."""

import argparse
from pathlib import Path

import numpy as np

from archive_audit import ROOT, fingerprint, read_json, sha256, write_json
from infer_qwen import POLICY, normalized


def score(args):
    from qwen_runtime import V1Scorer, identity

    frozen = read_json(args.manifest)
    manifest_sha = sha256(args.manifest)
    cases = [normalized(c) for c in frozen["cases"]][args.rank::args.world_size]
    if not cases:
        raise ValueError("Empty rank")
    official = V1Scorer()
    binding = {"protocol": "NAVSIM v1.1 single-trajectory PDMS", "source": fingerprint(args.manifest),
               "code": fingerprint(Path(__file__)), "runtime": identity(),
               "rank": args.rank, "world_size": args.world_size}
    binding_path = args.output / f"binding-{args.rank:02d}.json"
    if binding_path.exists() and read_json(binding_path) != binding:
        raise ValueError(f"Rank score binding differs {binding_path}")
    write_json(binding_path, binding)
    binding_sha = sha256(binding_path)
    receipts = {}
    slot_keys = [(branch, head, j) for branch, head, _, seeds in POLICY for j in range(len(seeds))]
    for case in cases:
        tok = case["token"]
        raw_path = args.inference / f"{tok}.json"
        pred = read_json(raw_path)
        prediction_sha = sha256(raw_path)
        actions = pred["actions"]
        if pred["manifest_sha256"] != manifest_sha or pred["token"] != tok:
            raise ValueError(f"Invalid input provenance for {tok}")
        slots = [(r["branch"], r["head"], r["branch_candidate_index"]) for r in actions]
        if slots != slot_keys or [r["candidate_index"] for r in actions] != list(range(len(actions))):
            raise ValueError(f"Invalid candidate identities {tok}")
        identities = dict(token=tok, drive=case["recording"], source_score_binding=binding_sha,
                          prediction_sha256=prediction_sha, original_labeled_cache=case["scoring"]["cache_v1"])
        out = args.output / "rows" / f"{tok}.json"
        if out.exists():
            existing = read_json(out)
            if any(existing[k] != v for k, v in identities.items()):
                raise ValueError(f"Existing evaluation no longer matches inputs {tok}")
        else:
            rows = official.score(case, actions)
            of = [{**r, "branch": a["branch"], "slot": a["candidate_index"]} for r, a in zip(rows, actions, strict=True)]
            if not np.isfinite([r["score"] for r in of]).all():
                raise ValueError(f"Nonfinite official result {tok}")
            write_json(out, {**identities, "candidates": of})
            print(f"score rank={args.rank} token={tok} candidates={len(of)}", flush=True)
        receipts[tok] = sha256(out)
    write_json(args.output / f"rank-{args.rank:02d}.json", {"binding_sha256": binding_sha, "receipts": receipts})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("inference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    args = parser.parse_args()
    if (ROOT / "results/native") not in args.output.resolve().parents:
        parser.error("Choose an output directory inside results/native")
    score(args)
