"""Score future native TUNE candidates independently on CPU and pack a ranking bank."""

import argparse
import fcntl
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

import numpy as np

from navsim_native_bank import K, MANIFEST, ROOT, check_bank
from qwen_cohort import digest, read, write_local


def load_predictions(root, case, manifest_sha):
    token = case["query"]["token"]
    path = root / f"{token}.json"
    if not path.is_file():
        return None
    saved = read(path)
    if saved["manifest_sha256"] != manifest_sha or saved["token"] != token:
        raise ValueError(f"Different frozen scenario for {token}")
    actions = saved["actions"]
    if (len(actions) != K or [row["action_seed"] for row in actions] != case["action_seeds"]
            or any(row["head"] != "rl" or row["candidate_index"] != j for j, row in enumerate(actions))
            or len({row["expert_noise_sha256"] for row in actions}) != K):
        raise ValueError(f"Unexpected ordered native bank or actual action noises for {token}")
    return path, actions


def score(root, follow=False):
    from qwen_runtime import V1Scorer

    manifest_sha = digest(MANIFEST)
    manifest = read(MANIFEST)
    if read(ROOT / "preregistration.json")["manifest_sha256"] != manifest_sha:
        raise ValueError("Official generation must follow the frozen ranking protocol")
    runner = V1Scorer()
    done = set()
    started = monotonic()
    with (ROOT / "official-score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            for case in manifest["cases"]:
                token = case["query"]["token"]
                if token in done:
                    continue
                source = load_predictions(root, case, manifest_sha)
                if source is None:
                    continue
                path, actions = source
                source_sha = digest(path)
                target = ROOT / "scores" / f"{token}.json"
                if target.is_file():
                    existing = read(target)
                    if (existing["manifest_sha256"], existing["source_sha256"]) != (manifest_sha, source_sha):
                        raise ValueError(f"Different frozen candidate pool for {token}")
                else:
                    case_started = monotonic()
                    scores = runner.score(case, actions)
                    if len(scores) != K or [row["seed"] for row in scores] != case["action_seeds"]:
                        raise RuntimeError(f"Wrong official score order for {token}")
                    write_local(target, {"manifest_sha256": manifest_sha, "source_sha256": source_sha,
                                         "token": token, "protocol": "NAVSIM v1.1 official candidate-by-candidate PDMS",
                                         "scores": scores, "scoring_seconds": monotonic() - case_started})
                done.add(token)
                if len(done) % 10 == 0 or len(done) == manifest["n"]:
                    print(f"Sealed official singleton receipts {len(done)}/{manifest['n']}, {monotonic() - started:.1f}s", flush=True)
            if len(done) == manifest["n"] or not follow:
                break
            sleep(4)
    write_local(ROOT / "official-state.json", {"complete": len(done), "expected": manifest["n"],
                "manifest_sha256": manifest_sha, "elapsed_s": monotonic() - started})
    print(f"Official individual candidate scoring receipts: {len(done)}/{manifest['n']}", flush=True)


def pack(root):
    manifest_sha = digest(MANIFEST)
    cases = read(MANIFEST)["cases"]
    n = len(cases)
    bank = {"trajectories": np.full((n, K, 8, 3), np.nan, dtype=np.float32),
            "native_trajectories": np.full((n, K, 50, 3), np.nan, dtype=np.float32),
            "scores_0_1": np.full((n, K), np.nan, dtype=np.float64),
            "token": np.asarray([c["query"]["token"] for c in cases]),
            "session": np.asarray([c["session"] for c in cases]),
            "action_seed": np.asarray([c["action_seeds"] for c in cases], dtype=np.uint32),
            "valid": np.zeros(n, dtype=bool)}
    receipts = []
    for i, case in enumerate(cases):
        token = case["query"]["token"]
        source = load_predictions(root, case, manifest_sha)
        scored = ROOT / "scores" / f"{token}.json"
        if source is None or not scored.is_file():
            receipts.append({"token": token, "prediction_exists": source is not None, "score_exists": scored.is_file()})
            continue
        path, actions = source
        labels = read(scored)
        if (labels["manifest_sha256"] != manifest_sha or labels["source_sha256"] != digest(path)
                or [row["seed"] for row in labels["scores"]] != case["action_seeds"]):
            raise ValueError(f"Label lineage diverged for {token}")
        bank["trajectories"][i] = [row["submitted_trajectory"] for row in actions]
        bank["native_trajectories"][i] = [row["native_trajectory"] for row in actions]
        if not np.isfinite(bank["native_trajectories"][i]).all() or not np.array_equal(
                bank["trajectories"][i], bank["native_trajectories"][i, :, 4:40:5]):
            raise ValueError(f"Wrong native 10 Hz to 2 Hz conversion for {token}")
        bank["scores_0_1"][i] = [row["score"] for row in labels["scores"]]
        bank["valid"][i] = True
        receipts.append({"token": token, "prediction_exists": True, "score_exists": True,
                         "prediction_sha256": labels["source_sha256"], "score_sha256": digest(scored)})
    check_bank(bank, cases, expected_k=K)
    final = ROOT / "tune-bank.npz"
    with NamedTemporaryFile(mode="wb", dir=ROOT, delete=False) as temporary:
        try:
            np.savez_compressed(temporary, **bank)
            temporary.flush()
            Path(temporary.name).replace(final)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    write_local(ROOT / "tune-coverage.json", {"expected": n, "complete": int(bank["valid"].sum()),
                "manifest_sha256": manifest_sha, "bank_sha256": digest(final), "cases": receipts})
    print(f"Native evaluation input: {bank['valid'].sum()}/{n} intact scenarios.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "pack"))
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    if args.stage == "score":
        score(args.predictions, args.follow)
    else:
        if args.follow:
            parser.error("Only scoring can follow incoming inference")
        pack(args.predictions)
