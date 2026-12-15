"""Freeze TUNE development and confirmation memberships without opening any scores."""

from collections import defaultdict
from pathlib import Path

import score


SEED = 20261202
DEV_SESSIONS = 6
DEV_BUDGET = 1600


def rank(value):
    return score.sha256(f"{SEED}:{value}".encode()).hexdigest()


def main():
    source = score.V2 / "resources/DATA.json"
    data = score.read(source)
    by_log = defaultdict(list)
    by_session = defaultdict(set)
    tune = [data["rows"][i] for i in data["indices"]["TUNE"]]
    for row in tune:
        by_log[row["log_name"]].append(row)
        by_session[row["session"]].add(row["log_name"])
    if len(tune) != score.COUNTS["TUNE"] or len({row["token"] for row in tune}) != len(tune):
        raise ValueError("Unexpected TUNE population")
    dev_sessions = sorted(by_session, key=rank)[:DEV_SESSIONS]
    dev_recordings = set().union(*(by_session[session] for session in dev_sessions))
    dev = {min(by_session[session], key=rank) for session in dev_sessions}
    count = sum(len(by_log[recording]) for recording in dev)
    if count > DEV_BUDGET:
        raise ValueError("At least one whole log per development recording exceeds the budget")
    for recording in sorted(dev_recordings - dev, key=rank):
        if count + len(by_log[recording]) <= DEV_BUDGET:
            dev.add(recording)
            count += len(by_log[recording])
    confirmation = set(by_log) - dev_recordings
    output = score.TASK / "evidence/native/tune-panels"
    output.mkdir(parents=True, exist_ok=True)
    source_hash = score.digest(source)
    descriptor = {"split": "TUNE", "source_sha256": source_hash, "seed": SEED, "dev_budget": DEV_BUDGET,
                  "dev_eligible_source_recordings": DEV_SESSIONS, "generator_sha256": score.digest(Path(__file__))}
    for name, membership in (("dev", dev), ("confirmation", confirmation), ("unused-dev-recordings", dev_recordings - dev)):
        logs = sorted(membership)
        rows = [row for log in logs for row in sorted(by_log[log], key=lambda r: r["frame_index"])]
        adjacent = sum(a["log_name"] == b["log_name"] and b["frame_index"] - a["frame_index"] == 1 for a,b in zip(rows, rows[1:]))
        content = {**descriptor, "panel": name, "tokens": [r["token"] for r in rows], "log_segments": logs,
                   "source_recordings": sorted({r["session"] for r in rows}), "nominal_half_second_pairs": adjacent}
        path = output / f"{name}.json"
        if path.exists() and score.read(path) != content:
            raise ValueError(f"Existing panel identity changed: {path}")
        score.dump(path, content)
        print(f"{name} {len(rows)} tokens / {len(logs)} logs / {len(content['source_recordings'])} recordings / {adjacent} pairs", flush=True)


if __name__ == "__main__":
    main()
