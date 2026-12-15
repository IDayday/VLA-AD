"""Freeze public NAVTEST inputs without reading any model or scoring outputs."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import pickle

from qwen_cohort import PILOT, QUERIES, SCORING, digest, drive_id, read, write_local


SALT = "icml27-coupled-feedback-external-v1"
EXPECTED_CASES = 128
SEEDS_PER_BRANCH = 32
MANIFEST = PILOT / "inputs/qwen-navtest-lockbox.json"
BRANCHES = ("il_greedy", "rl_greedy", "rl_sampled")


def hashed(kind, *parts):
    return sha256(":".join((SALT, kind, *map(str, parts))).encode()).digest()


def seed(kind, *parts):
    return int.from_bytes(hashed(kind, *parts)[:4], "big")


def freeze():
    queries = read(QUERIES)
    grouped = defaultdict(lambda: defaultdict(list))
    for scoring in read(SCORING)["TEST"]:
        query = queries[scoring["query"]]
        if "TEST" not in query["splits"] or any(query[key] != scoring[key] for key in ("token", "log_name")):
            raise ValueError(f"Inconsistent official NAVTEST sources for {scoring['token']}")
        log = query["log_name"]
        grouped[drive_id(log)][log].append({"query_id": scoring["query"], "query": query, "scoring": scoring})

    sessions = sorted(grouped, key=lambda s: (hashed("session", s), s))
    all_logs = {s: sorted(grouped[s], key=lambda log: (hashed("log", log), log)) for s in sessions}
    chosen = []
    seen_scenes = set()
    configured_seeds = set()
    for log_index in range(max(map(len, all_logs.values()))):
        for session in sessions:
            logs = all_logs[session]
            if log_index >= len(logs):
                continue
            log = logs[log_index]
            candidates = sorted(grouped[session][log], key=lambda case: hashed("token", case["query"]["token"]))
            with Path(candidates[0]["query"]["raw_path"]).open("rb") as stream:
                frames = pickle.load(stream)
            for case in candidates:
                query = case["query"]
                token = query["token"]
                frame = frames[query["frame_index"]]
                if frame["token"] != token:
                    raise ValueError(f"Official anchor token mismatch for {token}")
                scene = frame["scene_token"]
                if scene in seen_scenes:
                    continue
                seen_scenes.add(scene)
                history = frames[query["frame_index"] - 3:query["frame_index"] + 1]
                if len(history) != 4:
                    raise ValueError(f"Incomplete history for {token}")
                noises = []
                for i in range(SEEDS_PER_BRANCH):
                    counter = 0
                    draw = seed("action", token, i, counter)
                    while draw in configured_seeds:
                        counter += 1
                        draw = seed("action", token, i, counter)
                    noises.append(draw)
                    configured_seeds.add(draw)
                chosen.append({"index": len(chosen), "role": "external_lockbox", "session": session,
                               "scene": scene, "navigation_raw": list(map(int, frame["driving_command"])),
                               "history_timestamps_us": [int(row["timestamp"]) for row in history],
                               "history_frame_tokens": [row["token"] for row in history],
                               "text_seed": seed("text", token), "action_seeds": noises, **case})
                break
            if len(chosen) == EXPECTED_CASES:
                break
        if len(chosen) == EXPECTED_CASES:
            break
    if len(chosen) != EXPECTED_CASES:
        raise ValueError(f"Only {len(chosen)} distinct NAVTEST scenes in the session/log traversal")
    value = {"dataset": "NAVSIM v1.1 NAVTEST", "source_split": "TEST", "salt": SALT,
             "expected_cases": EXPECTED_CASES, "branches": BRANCHES, "candidates_per_branch": SEEDS_PER_BRANCH,
             "shard_size": 16, "noise_blocks": [[0, 16], [16, 32]], "score_scale": [0, 1],
             "sampled_text": {"temperature": 0.7, "top_p": 0.95, "top_k": 0},
             "selection": "SHA-256 session order with one log per session per round, SHA-256 log and anchor-token order, distinct raw scene_token and no score filter",
             "population_counts": {"sessions": len(grouped), "logs": sum(map(len, all_logs.values())),
                 "queries": sum(len(items) for session_logs in grouped.values() for items in session_logs.values())},
             "source_sha256": {str(path): digest(path) for path in (QUERIES, SCORING, Path(__file__))},
             "cases": chosen}
    if MANIFEST.exists():
        before = read(MANIFEST)
        if before != {**value, "branches": list(BRANCHES)}:
            raise ValueError(f"Frozen manifest already exists at {MANIFEST} with different contents")
    else:
        write_local(MANIFEST, value)
    print(f"frozen {len(chosen)} input scenes across {len({row['session'] for row in chosen})} sessions; "
          f"{len(configured_seeds)} distinct action seed draws", flush=True)


if __name__ == "__main__":
    freeze()
