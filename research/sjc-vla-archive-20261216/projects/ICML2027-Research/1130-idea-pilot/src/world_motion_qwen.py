"""Extract fresh language-state and shared-seed actions on slow/fast visual twins."""

import argparse
import os
from pathlib import Path
from time import perf_counter

from qwen_cohort import digest, read, write_local
from world_motion_inputs import MANIFEST, ROOT, WORLDS, cases_across_manifests
from world_view_inputs import require
from world_view_qwen import infer_pair, qwen_identity, valid_shared_focal


def completed(path, case, render, heads, seeds, revision, repeated):
    target = path / "ACTIONS.json"
    if not target.exists():
        return False
    previous = read(target)
    expected = {(world, head, seed) for world in WORLDS for head in heads for seed in seeds}
    observed = {(row["world"], row["head"], row["seed"]) for row in previous["actions"]}
    require(expected == observed and len(observed) == len(previous["actions"])
            and previous["pair_id"] == case["pair_id"] and previous["frames_sha256"] == render["frames_sha256"]
            and previous["runtime"]["weights_revision"] == revision
            and previous["render_receipt_sha256"] == digest(path / "RENDER.json")
            and previous["vlm_vectors_sha256"] == digest(path / "VLM.npz"),
            f"Existing temporal inference differs from the frozen request: {path}")
    if not repeated:
        return True
    repeat_path = path / "REPEATED_CURRENT.json"
    if not repeat_path.exists():
        return False
    static = read(repeat_path)
    require(static["paired_actions_sha256"] == digest(target)
            and static["vlm_vectors_sha256"] == digest(path / "VLM_REPEATED_CURRENT.npz"),
            f"Repeated-current sidecar changed: {path}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--heads", choices=("il", "rl"), nargs="+", default=["rl", "il"])
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--repeated-current", action="store_true")
    parser.add_argument("--skip-unqualified", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Bind exactly one authorized GPU")
    require(len(args.heads) == len(set(args.heads)), "Duplicate action head")
    roster = [case for group in cases_across_manifests(args.manifest or [MANIFEST], args.cases, args.rank, args.shards)
              for case in group]
    if not roster:
        return
    from qwen_runtime import QwenPilot

    load_started = perf_counter()
    policy = QwenPilot("both" if len(args.heads) == 2 else args.heads[0])
    load_seconds = perf_counter() - load_started
    identity = qwen_identity()
    identity["model_load_s_once_per_process"] = load_seconds
    for case in roster:
        seeds = tuple(args.seeds or (case["reference_action_seed"],))
        require(len(seeds) == len(set(seeds)), "Duplicate action seeds")
        path = ROOT / "rendered" / case["id"]
        if args.skip_unqualified and (path / "RENDER_FAILED.json").is_file():
            print(f"{case['id']}: rendering excluded by native physical prefix checks", flush=True)
            continue
        render = read(path / "RENDER.json")
        if args.skip_unqualified and not valid_shared_focal(render):
            write_local(path / "INFERENCE_SKIPPED.json", {
                "case_id": case["id"], "render_sha256": digest(path / "RENDER.json"),
                "reason": "Frozen native current/oldest endpoint equality was not satisfied",
            })
            print(f"{case['id']}: excluded by frozen endpoint equality checks", flush=True)
            continue
        if completed(path, case, render, args.heads, seeds, identity["weights_revision"], args.repeated_current):
            print(f"{case['id']}: verified existing temporal inference", flush=True)
            continue
        infer_pair(case, path, policy, args.heads, seeds, identity, worlds=WORLDS,
                   repeated_current=args.repeated_current)
        print(f"{case['id']}: {len(WORLDS) * len(seeds) * len(args.heads)} Qwen twin actions", flush=True)


if __name__ == "__main__":
    main()
