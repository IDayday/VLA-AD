"""Audit shared input paths and build the compact real-data smoke cohort."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from batch_contract import BASELINE, RESOURCES, read, write
from nav_input import observations


def smoke(root, queries, bindings):
    groups = read(RESOURCES / "navhard-mapping.json")
    test_tokens = {row["token"] for row in bindings["TEST"]}
    group = min((row for row in groups.values() if row[0] in test_tokens),
                key=lambda row: (len(row[2]), row[0]))
    assert len(group[2]) > 0
    hard = {group[0], group[1], *(token for pair in group[2] for token in pair)}
    chosen = {}
    for split, rows in bindings.items():
        if split == "NAVHARD":
            chosen[split] = [row for row in rows if row["token"] in hard]
            continue
        if split == "TEST":
            selected = [row for row in rows if row["token"] in hard]
            if len(selected) == 2:
                chosen[split] = selected
                continue
        rows = sorted(rows, key=lambda row: (row["log_name"], queries[row["query"]]["frame_index"]))
        first, second = next((a, b) for a, b in zip(rows, rows[1:]) if a["log_name"] == b["log_name"] and
                             queries[b["query"]]["frame_index"] - queries[a["query"]]["frame_index"] == 1)
        chosen[split] = [first, second]
    keys = {row["query"] for rows in chosen.values() for row in rows}
    write(root / "nav-queries.json", {key: queries[key] for key in sorted(keys)})
    write(root / "nav-scoring.json", chosen)
    print("DSW smoke queries", {split: len(rows) for split, rows in chosen.items()}, group[0], flush=True)


def inspect_log(item, scoring):
    raw, cases = item
    paths = set()
    issues = []
    used = 0
    gaps = []
    for key, case in cases:
        try:
            _, _, cameras, _, regular = observations(case)
            if not regular:
                gaps.append(key)
            paths.update(Path(path) for frames in cameras.values() for path in frames)
            for row in scoring[key]:
                paths.add(Path(row["cache_v2"]))
                if row["cache_v1"] is not None:
                    paths.add(Path(row["cache_v1"]))
            used += 1
        except Exception as error:
            issues.append({"query": key, "raw": raw, "error": str(error)})
    issues.extend({"missing": str(path)} for path in sorted(paths) if not path.is_file())
    return used, len(paths), issues, gaps


def verify(root, queries, bindings):
    by_raw = defaultdict(list)
    scoring = defaultdict(list)
    for rows in bindings.values():
        for record in rows:
            scoring[record["query"]].append(record)
    for key, row in queries.items():
        by_raw[row["raw_path"]].append((key, row))
    issues, files, used, gaps = [], 0, 0, []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (count, checked, errors, missing_frames) in enumerate(pool.map(
                partial(inspect_log, scoring=scoring), by_raw.items())):
            used += count
            files += checked
            issues.extend(errors)
            gaps.extend(missing_frames)
            if (i + 1) % 100 == 0:
                print(f"NAVSIM logs {i + 1}/{len(by_raw)}, queries {used}, path checks {files}", flush=True)
    write(root / "input-audit.json", {"queries": used, "logs": len(by_raw), "path_checks": files, "issues": issues,
          "timestamp_gap_queries": gaps})
    if issues:
        raise ValueError(f"NAVSIM audit found {len(issues)} issues")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    queries = read(RESOURCES / "nav-queries.json")
    bindings = read(RESOURCES / "nav-scoring.json")
    (verify if args.audit else smoke)(args.output, queries, bindings)


if __name__ == "__main__":
    main()
