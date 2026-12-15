"""Freeze score-blind TUNE inputs and load native candidate banks on CPU."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import pickle

import numpy as np

from qwen_cohort import PILOT, QUERIES, SCORING, digest, drive_id, read, write_local
from qwen_lockbox_manifest import MANIFEST as NAVTEST

ROOT = PILOT / "results/navsim-native-bank"
MANIFEST = ROOT / "tune-inputs.json"
EXPLORATION = PILOT / "results/qwen-navtest-lockbox/lockbox.npz"
SALT = "icml27-navsim-native-ranking-tune-v1"
N = 160
K = 16


def stable(kind, *keys):
    return sha256(":".join((SALT, kind, *map(str, keys))).encode()).digest()


def freeze():
    query_table = read(QUERIES)
    declared = read(SCORING)["TUNE"]
    heldout = read(NAVTEST)["cases"]
    excluded_sessions = {drive_id(row["query"]["log_name"]) for row in heldout}
    excluded_scenes = {row["scene"] for row in heldout}
    excluded_tokens = {row["query"]["token"] for row in heldout}
    groups = defaultdict(lambda: defaultdict(list))
    for scoring in declared:
        query = query_table[scoring["query"]]
        if "TUNE" not in query["splits"] or any(scoring[k] != query[k] for k in ("log_name", "token")):
            raise ValueError(f"Official TUNE binding changed at {scoring['token']}")
        log = query["log_name"]
        session = drive_id(log)
        if session not in excluded_sessions and query["token"] not in excluded_tokens:
            groups[session][log].append({"query_id": scoring["query"], "query": query, "scoring": scoring})

    sessions = sorted(groups, key=lambda session: (stable("session", session), session))
    logs = {session: sorted(groups[session], key=lambda log: (stable("log", log), log)) for session in sessions}
    population = []
    used_scenes = set(excluded_scenes)
    used_seeds = set()
    for round_index in range(max(map(len, logs.values()))):
        for session in sessions:
            if round_index >= len(logs[session]):
                continue
            log = logs[session][round_index]
            candidates = sorted(groups[session][log], key=lambda row: stable("token", row["query"]["token"]))
            with Path(candidates[0]["query"]["raw_path"]).open("rb") as stream:
                frames = pickle.load(stream)
            for item in candidates:
                current = item["query"]["frame_index"]
                frame = frames[current]
                token = item["query"]["token"]
                if frame["token"] != token or len(frames[current - 3:current + 1]) != 4:
                    raise ValueError(f"Invalid raw scene history at {token}")
                scene = frame["scene_token"]
                if scene in used_scenes:
                    continue
                history = frames[current - 3:current + 1]
                seeds = []
                for j in range(K):
                    attempt = 0
                    seed = int.from_bytes(stable("action", token, j, attempt)[:4], "big")
                    while seed in used_seeds:
                        attempt += 1
                        seed = int.from_bytes(stable("action", token, j, attempt)[:4], "big")
                    seeds.append(seed)
                    used_seeds.add(seed)
                used_scenes.add(scene)
                population.append({"index": len(population), "role": "external_native_ranking", "scene": scene,
                                   "session": session, "action_seeds": seeds, "navigation_raw": list(map(int, frame["driving_command"])),
                                   "history_timestamps_us": [int(x["timestamp"]) for x in history],
                                   "history_frame_tokens": [x["token"] for x in history], **item})
                break
            if len(population) == N:
                break
        if len(population) == N:
            break
    if len(population) != N or len({row["session"] for row in population}) != len(groups):
        raise ValueError("The TUNE roster did not retain the requested coverage")
    result = {"dataset": "NAVSIM v1.1", "source_split": "TUNE", "n": N, "candidates": K, "salt": SALT,
              "generation_arm": "Qwen-Drive 1.0-4B RL, native history, one greedy language turn per scene",
              "selection": "score-blind salted round robin over full date/vehicle sessions, one anchor per log, distinct raw scene tokens",
              "available_tune_cases": len(declared), "available_disjoint_sessions": len(groups),
              "available_disjoint_logs": sum(map(len, logs.values())), "excluded_test_sessions": sorted(excluded_sessions),
              "source_sha256": {str(p): digest(p) for p in (QUERIES, SCORING, NAVTEST, Path(__file__).resolve())},
              "cases": population}
    if MANIFEST.is_file():
        if read(MANIFEST) != result:
            raise ValueError("Previously frozen external ranking roster changed")
    else:
        write_local(MANIFEST, result)
    print(f"Frozen {N} scenes from {len(groups)} TUNE sessions, disjoint from {len(excluded_sessions)} NAVTEST sessions.", flush=True)


def load_exploration(*, allow_scores=False):
    """Ingest the archived RL greedy submission grid without opening scores by default."""
    manifest = read(NAVTEST)
    with np.load(EXPLORATION, allow_pickle=False) as bank:
        branch = list(bank["branch"]).index("rl_greedy")
        output = {"trajectories": bank["trajectories"][:, branch], "valid": bank["valid"],
                  "token": bank["token"], "session": bank["session"], "action_seed": bank["action_seed"]}
        if allow_scores:
            output["scores_0_1"] = bank["scores_0_1"][:, branch]
    check_bank(output, manifest["cases"], expected_k=32)
    return output


def check_bank(bank, cases, *, expected_k):
    expected = len(cases)
    tokens = [c["query"]["token"] for c in cases]
    sessions = [c["session"] for c in cases]
    if list(bank["token"]) != tokens or list(bank["session"]) != sessions or bank["valid"].shape != (expected,):
        raise ValueError("Candidate bank scene identity or coverage differs from the frozen inputs")
    plans = bank["trajectories"]
    seeds = bank["action_seed"]
    if (plans.shape != (expected, expected_k, 8, 3) or seeds.shape != (expected, expected_k)
            or not np.array_equal(seeds, [c["action_seeds"] for c in cases])
            or not np.isfinite(plans[bank["valid"]]).all() or not np.isnan(plans[~bank["valid"]]).all()):
        raise ValueError("Invalid candidate dimensions, seeds, values or missingness")
    if "scores_0_1" in bank:
        values = bank["scores_0_1"]
        if (values.shape != (expected, expected_k) or not np.isfinite(values[bank["valid"]]).all()
                or np.any((values[bank["valid"]] < 0) | (values[bank["valid"]] > 1))
                or not np.isnan(values[~bank["valid"]]).all()):
            raise ValueError("Scores are incomplete or outside NAVSIM v1.1 PDMS scale")


def consensus_cost(trajectories):
    """Mean candidate-to-candidate XY distance over the common eight time points."""
    xy = np.asarray(trajectories)[..., :2]
    pairwise = np.linalg.norm(xy[..., :, None, :, :] - xy[..., None, :, :, :], axis=-1)
    return pairwise.mean(axis=(-1, -2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "exploration-check"))
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        result = load_exploration()
        assert consensus_cost(result["trajectories"][result["valid"]]).shape[1] == 32
        print(f"RL greedy exploration shape {result['trajectories'].shape}; no score arrays opened.", flush=True)
