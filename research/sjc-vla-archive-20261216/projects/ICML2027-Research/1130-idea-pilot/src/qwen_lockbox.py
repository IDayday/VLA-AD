"""Run the frozen NAVTEST lockbox, logging coverage and timing only."""

import argparse
from contextlib import contextmanager
import fcntl
from itertools import chain
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
import traceback

from qwen_cohort import PILOT, digest, read, write_local
from qwen_lockbox_manifest import BRANCHES, EXPECTED_CASES, MANIFEST, SEEDS_PER_BRANCH
from qwen_runtime import QwenPilot, V1Scorer, identity, np, torch


ROOT = PILOT / "results/qwen-navtest-lockbox"


def case_path(kind, case):
    index, token = case["index"], case["query"]["token"]
    return ROOT / kind / f"{index // 16:02d}" / f"{index:03d}-{token}.json"


def status(stage, **fields):
    write_local(ROOT / f"{stage}-state.json", fields)


@contextmanager
def stage_lock(stage):
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / f"{stage}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def attempt(stage, case, work, retries):
    target = case_path(stage, case)
    if target.exists():
        return True
    tag = target.stem
    errors = ROOT / "errors" / stage
    prior = len(list(errors.glob(f"{tag}.*.json")))
    for trial in range(prior + 1, prior + retries + 1):
        try:
            write_local(target, work(case))
            return True
        except Exception as exc:
            write_local(errors / f"{tag}.{trial:02d}.json", {"case": case, "error_type": type(exc).__name__,
                        "message": str(exc), "traceback": traceback.format_exc(), "attempt": trial})
            print(f"{stage} {tag} attempt={trial} error={type(exc).__name__}", flush=True)
            if stage == "predictions":
                torch.cuda.empty_cache()
    return False


def infer_case(policy, case, batch_size, manifest_sha):
    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    prepared = policy.prepare(case)
    expected = {"scene": case["scene"], "navigation_raw": case["navigation_raw"],
                "history_frame_tokens": case["history_frame_tokens"],
                "published_timestamps_us": case["history_timestamps_us"]}
    if any(prepared.observation[key] != value for key, value in expected.items()):
        raise ValueError("Prepared scene metadata disagrees with the frozen NAVTEST input")
    prepare_s = monotonic() - start
    action_seeds = case["action_seeds"]
    noises = policy.sample_noise(action_seeds)

    def generate(text_seed):
        started = monotonic()
        turn = policy.generate(prepared, text_seed=text_seed, temperature=0.7, top_p=0.95)
        torch.cuda.synchronize()
        return turn, monotonic() - started

    def plan(name, turn, text_s):
        head = name.split("_")[0]
        actions = []
        timings = []
        for i in range(0, SEEDS_PER_BRANCH, batch_size):
            started = monotonic()
            new_actions = policy.plan_batch(prepared, turn, action_seeds[i:i + batch_size],
                                            head=head, noise=noises[i:i + batch_size])
            torch.cuda.synchronize()
            elapsed = monotonic() - started
            timings.append({"start": i, "stop": i + len(new_actions), "seconds": elapsed})
            for j, action in enumerate(new_actions, i):
                action["candidate_index"] = j
                del action["expert_noise"]
            actions.extend(new_actions)
        return {"name": name, "turn": turn.receipt, "actions": actions,
                "action_batches": timings, "action_s": sum(row["seconds"] for row in timings),
                "text_generation_s": text_s}

    greedy, greedy_s = generate(None)
    branches = [plan("il_greedy", greedy, greedy_s), plan("rl_greedy", greedy, 0.0)]
    del greedy
    sampled, sampled_s = generate(case["text_seed"])
    branches.append(plan("rl_sampled", sampled, sampled_s))
    base = branches[0]["actions"]
    for branch in branches[1:]:
        if [a["expert_noise_sha256"] for a in branch["actions"]] != [a["expert_noise_sha256"] for a in base]:
            raise RuntimeError("Actual action noises diverged across lockbox branches")
    if len({a["expert_noise_sha256"] for a in base}) != SEEDS_PER_BRANCH:
        raise RuntimeError("An action noise tensor was repeated within a scene")
    elapsed = monotonic() - start
    memory = torch.cuda.max_memory_allocated()
    print(f"predictions {case['index'] + 1}/{EXPECTED_CASES} {case['query']['token']} "
          f"{elapsed:.2f}s peak={memory / 2**30:.2f} GiB", flush=True)
    return {"manifest_sha256": manifest_sha, "case": case, "observation": prepared.observation,
            "prepare_s": prepare_s, "elapsed_s": elapsed, "peak_torch_allocated_bytes": memory,
            "batch_size": batch_size, "branches": branches}


def infer(args, manifest, manifest_sha):
    binding = {"manifest_sha256": manifest_sha, "batch_size": args.batch_size, "model": identity(),
               "lockbox_sha256": digest(Path(__file__))}
    binding_file = ROOT / "infer-binding.json"
    if binding_file.exists() and read(binding_file) != binding:
        raise ValueError("Lockbox inference binding changed; retain the frozen configuration")
    write_local(binding_file, binding)
    policy = None
    failures = 0
    start = monotonic()
    for case in manifest["cases"]:
        if not case_path("predictions", case).exists():
            if policy is None:
                policy = QwenPilot("both")
            success = attempt("predictions", case, lambda row: infer_case(policy, row, args.batch_size, manifest_sha),
                              args.retries)
            failures += int(not success)
        remaining = EXPECTED_CASES - case["index"] - 1
        status("infer", terminal=False, attempted=case["index"] + 1, failures=failures, remaining=remaining,
               elapsed_s=monotonic() - start)
    status("infer", terminal=True, attempted=EXPECTED_CASES, failures=failures, remaining=0,
           elapsed_s=monotonic() - start)


def score_case(scorer, case, manifest_sha):
    prediction = case_path("predictions", case)
    row = read(prediction)
    if row["case"] != case or row["manifest_sha256"] != manifest_sha:
        raise ValueError("Prediction and lockbox manifest disagree")
    if [branch["name"] for branch in row["branches"]] != list(BRANCHES):
        raise ValueError("Prediction is missing a required branch")
    if any([action["action_seed"] for action in branch["actions"]] != case["action_seeds"]
           for branch in row["branches"]):
        raise ValueError("Prediction has incorrect action seeds")
    start = monotonic()
    ordered = iter(scorer.score(case, chain.from_iterable(branch["actions"] for branch in row["branches"])))
    scores = {branch["name"]: [next(ordered) for _ in branch["actions"]] for branch in row["branches"]}
    elapsed = monotonic() - start
    print(f"scores {case['index'] + 1}/{EXPECTED_CASES} {case['query']['token']} "
          f"{elapsed:.2f}s (96 official single-candidate calls)", flush=True)
    return {"manifest_sha256": manifest_sha, "prediction_sha256": digest(prediction),
            "token": case["query"]["token"], "session": case["session"], "elapsed_s": elapsed,
            "protocol": "NAVSIM_v1.1_PDMS", "score_scale": [0, 1], "branches": scores}


def score(args, manifest, manifest_sha):
    torch.set_num_threads(1)
    scorer = V1Scorer()
    seen = set()
    scored = 0
    failed = 0
    start = monotonic()
    while True:
        for case in manifest["cases"]:
            index = case["index"]
            if index in seen or not case_path("predictions", case).is_file():
                continue
            success = attempt("scores", case, lambda row: score_case(scorer, row, manifest_sha), args.retries)
            scored += int(success)
            failed += int(not success)
            seen.add(index)
            status("score", terminal=False, scored=scored, failures=failed, elapsed_s=monotonic() - start)
        inference = ROOT / "infer-state.json"
        if not args.follow or len(seen) == EXPECTED_CASES:
            break
        if inference.exists() and read(inference)["terminal"]:
            pending = any(case["index"] not in seen and case_path("predictions", case).is_file()
                          for case in manifest["cases"])
            if not pending:
                break
            continue
        sleep(2)
    status("score", terminal=True, scored=scored, failures=failed, missing_predictions=EXPECTED_CASES - len(seen),
           elapsed_s=monotonic() - start)


def assemble(manifest, manifest_sha):
    out = ROOT / "lockbox.npz"
    poses = np.full((EXPECTED_CASES, len(BRANCHES), SEEDS_PER_BRANCH, 8, 3), np.nan, dtype=np.float32)
    pdms = np.full((EXPECTED_CASES, len(BRANCHES), SEEDS_PER_BRANCH), np.nan, dtype=np.float64)
    valid = np.zeros(EXPECTED_CASES, dtype=bool)
    receipts = []
    for case in manifest["cases"]:
        index = case["index"]
        pred = case_path("predictions", case)
        scored = case_path("scores", case)
        if pred.is_file() and scored.is_file():
            prediction, scores = read(pred), read(scored)
            if scores["prediction_sha256"] != digest(pred) or any(
                    data["manifest_sha256"] != manifest_sha for data in (prediction, scores)):
                raise ValueError(f"Artifact digests diverged for case {index}")
            for b, name in enumerate(BRANCHES):
                actions = prediction["branches"][b]["actions"]
                metrics = scores["branches"][name]
                if [r["seed"] for r in metrics] != case["action_seeds"]:
                    raise ValueError(f"Score rows reordered for case {index}/{name}")
                poses[index, b] = [r["submitted_trajectory"] for r in actions]
                pdms[index, b] = [r["score"] for r in metrics]
            if not np.isfinite(poses[index]).all() or not np.isfinite(pdms[index]).all():
                raise ValueError(f"Invalid prediction or score for case {index}")
            valid[index] = True
        receipts.append({"index": index, "token": case["query"]["token"], "session": case["session"],
                         "prediction": str(pred) if pred.is_file() else None, "score": str(scored) if scored.is_file() else None,
                         "valid": bool(valid[index])})
    with NamedTemporaryFile(mode="wb", dir=ROOT, delete=False) as tmp:
        try:
            np.savez_compressed(tmp, trajectories=poses, scores_0_1=pdms, scores_0_100=100 * pdms, valid=valid,
                                branch=np.asarray(BRANCHES), token=np.asarray([r["token"] for r in receipts]),
                                session=np.asarray([r["session"] for r in receipts]),
                                action_seed=np.asarray([r["action_seeds"] for r in manifest["cases"]], dtype=np.uint32),
                                text_seed=np.asarray([r["text_seed"] for r in manifest["cases"]], dtype=np.uint32))
            tmp.flush()
            os.replace(tmp.name, out)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    write_local(ROOT / "coverage.json", {"manifest_sha256": manifest_sha, "npz_sha256": digest(out),
                "expected_cases": EXPECTED_CASES, "valid_cases": int(valid.sum()), "receipts": receipts})
    print(f"assembled {valid.sum()}/{EXPECTED_CASES} with original denominator", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    predict = sub.add_parser("infer")
    evaluate = sub.add_parser("score")
    sub.add_parser("assemble")
    predict.add_argument("--batch-size", type=int, choices=(4, 8, 16, 32), default=8)
    predict.add_argument("--retries", type=int, default=2)
    evaluate.add_argument("--retries", type=int, default=2)
    evaluate.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    manifest_sha = digest(MANIFEST)
    manifest = read(MANIFEST)
    with stage_lock(args.stage):
        if args.stage == "infer":
            status("infer", terminal=False, attempted=0, remaining=EXPECTED_CASES, failures=0)
            infer(args, manifest, manifest_sha)
        elif args.stage == "score":
            score(args, manifest, manifest_sha)
        else:
            assemble(manifest, manifest_sha)


if __name__ == "__main__":
    main()
