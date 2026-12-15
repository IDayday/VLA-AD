"""Freeze log-disjoint NAVSIM v1.1 pilot inputs before running the model."""

import argparse
from collections import defaultdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


PILOT = Path(__file__).resolve().parents[1]
QWEN = Path(os.environ.get("QWEN_PILOT_UPSTREAM", "/mnt/workspace/Qwen-Drive"))
BATCH1 = QWEN / "1126-batch1-baseline"
BATCH2 = QWEN / "1127-batch2-rl-v1-text-correction"
BATCH3 = QWEN / "1128-batch3-rl-representation-analysis"
BATCH4 = QWEN / "1128-batch4-rl-representation-intervention"
QUERIES = BATCH1 / "resources/nav-queries.json"
SCORING = BATCH1 / "resources/nav-scoring.json"


def read(path):
    return json.loads(path.read_bytes())


def write_local(path, value):
    path = path.resolve()
    if not path.is_relative_to(PILOT):
        raise ValueError(f"Write outside the pilot: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temp:
            json.dump(value, temp, ensure_ascii=False, allow_nan=False)
            temp.write("\n")
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def log_groups(scoring_rows, queries):
    groups = defaultdict(list)
    for entry in scoring_rows:
        query = queries[entry["query"]]
        if any(entry[key] != query[key] for key in ("token", "log_name")) or "TRAIN" not in query["splits"]:
            raise ValueError(f"Mismatched TRAIN bindings: {entry['token']}")
        groups[entry["log_name"]].append({"query_id": entry["query"], "query": query, "scoring": entry})
    return groups


def prior_tokens():
    phase_cases = [BATCH2 / part for part in ("work/cases", "phase3/work/cases")]
    phase4_replays = BATCH2 / "phase4/work/replay-index.json"
    representation = BATCH3 / "work/manifest.json"
    intervention = BATCH4 / "work/cases.json"
    exclusions = {}
    for path in phase_cases:
        if not path.is_dir():
            raise FileNotFoundError(path)
        exclusions[path] = {entry.stem for entry in path.glob("*.json")}
    exclusions[phase4_replays] = set(read(phase4_replays))
    rep = read(representation)
    exclusions[representation] = set(rep["rows"]) | set(rep["controls"])
    exclusions[intervention] = set(read(intervention))
    return exclusions


def drive_id(log):
    # nuPlan names split a named recording into numbered frame ranges.
    recording, first, last = log.rsplit("_", 2)
    if not (first.isdigit() and last.isdigit()):
        raise ValueError(f"Unknown log format: {log}")
    return recording


def freeze(seed, exploration_logs, heldout_logs, cases_per_log, *, strict_drives=False):
    scoring = read(SCORING)
    groups = log_groups(scoring["TRAIN"], read(QUERIES))
    token_log = {record["query"]["token"]: log for log, records in groups.items() for record in records}
    known_tokens = {entry["token"] for split in scoring.values() for entry in split}
    excluded_sources = prior_tokens()
    for tokens in excluded_sources.values():
        if tokens - known_tokens:
            raise ValueError(f"Prior cohort has unknown NAVSIM tokens: {sorted(tokens - known_tokens)[:4]}")
    excluded_logs = {token_log[token] for tokens in excluded_sources.values() for token in tokens if token in token_log}
    prior_drives = {drive_id(log) for log in excluded_logs}

    def order(label, key):
        return sha256(f"navsim-v1.1:{seed}:{label}:{key}".encode()).hexdigest()

    eligible = [log for log, records in groups.items() if len(records) >= cases_per_log and log not in excluded_logs]
    if strict_drives:
        eligible = [log for log in eligible if drive_id(log) not in prior_drives]
    eligible.sort(key=lambda log: (order("log", log), log))
    eligible_drive_count = len({drive_id(log) for log in eligible})
    selected = eligible
    if strict_drives:
        first_log_per_drive = {}
        for log in eligible:
            first_log_per_drive.setdefault(drive_id(log), log)
        drives = sorted(first_log_per_drive, key=lambda drive: (order("drive", drive), drive))
        selected = [first_log_per_drive[drive] for drive in drives]
    if len(selected) < exploration_logs + heldout_logs:
        raise ValueError(f"Only {len(selected)} eligible TRAIN {'drives' if strict_drives else 'logs'}")
    members = {"exploration": selected[:exploration_logs],
               "heldout": selected[exploration_logs:exploration_logs + heldout_logs]}
    cases = []
    for role, logs in members.items():
        for log in logs:
            def order_cases(record):
                token = record["query"]["token"]
                return order("token", token), token

            for record in sorted(groups[log], key=order_cases)[:cases_per_log]:
                for name in (record["query"]["raw_path"], record["scoring"]["cache_v1"]):
                    if not Path(name).is_file():
                        raise FileNotFoundError(name)
                cases.append({"role": role, **record})

    return {"dataset": "NAVSIM v1.1", "source_split": "TRAIN", "selection_seed": seed,
            "strict_drives": strict_drives, "train_drive_count": len({drive_id(log) for log in groups}),
            "cases_per_log": cases_per_log, "train_logs": len(groups), "train_cases": len(token_log),
            "exclusion_logs": sorted(excluded_logs), "targeted_prior_drive_count": len(prior_drives),
            "eligible_log_count": len(eligible), "eligible_drive_count": eligible_drive_count,
            "exclusion_sources": {str(path): {"tokens": len(tokens),
                                  "token_sha256": sha256("\n".join(sorted(tokens)).encode()).hexdigest()}
                                  for path, tokens in excluded_sources.items()},
            "source_sha256": {str(path): digest(path) for path in (QUERIES, SCORING)},
            "logs": members, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--exploration-logs", type=int, required=True)
    parser.add_argument("--heldout-logs", type=int, required=True)
    parser.add_argument("--cases-per-log", type=int, default=1)
    parser.add_argument("--strict-drives", action="store_true",
                        help="Select one log per capture drive and exclude drives containing prior targeted logs")
    args = parser.parse_args()
    if min(args.exploration_logs, args.heldout_logs, args.cases_per_log) <= 0:
        parser.error("Need positive exploration logs, held-out logs and cases per log")
    manifest = freeze(args.seed, args.exploration_logs, args.heldout_logs, args.cases_per_log,
                      strict_drives=args.strict_drives)
    write_local(args.output, manifest)
    print(f"Frozen {len(manifest['cases'])} cases across {len(manifest['logs']['exploration'])} exploration and "
          f"{len(manifest['logs']['heldout'])} held-out TRAIN logs")
