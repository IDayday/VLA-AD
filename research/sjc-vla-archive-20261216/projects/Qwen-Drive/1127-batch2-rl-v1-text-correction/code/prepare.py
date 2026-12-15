"""Join TRAIN scores to the exact accepted predictions without copying inputs."""
import csv
from collections import defaultdict
import gzip
import json
from pathlib import Path

from common import BATCH, FORMAL, MAIN_SEED, SEEDS, WORK, read, sha256, write


def main(low_score=False):
    output = WORK.parent / "phase3" / "work" if low_score else WORK
    accepted = read(FORMAL / "accepted/v1/acceptance.json")
    assert accepted["status"] == "accepted"
    manifest = read(BATCH / "resources/nav-scoring.json")["TRAIN"]
    by_token = {row["token"]: row for row in manifest}
    fields = {"token", "seed", "model"}
    zero = []
    for seed in SEEDS:
        path = FORMAL / f"nav-score/v1-train/v1-TRAIN/summary/rl-{seed}.csv.gz"
        with gzip.open(path, "rt") as stream:
            rows = {}
            for row in csv.DictReader(stream):
                token = row["token"]
                assert token not in rows and int(row["seed"]) == seed and row["model"] == "rl"
                rows[token] = {k: float(v) for k, v in row.items() if k not in fields}
        assert rows.keys() == by_token.keys() and len(rows) == accepted["scores"]["1"]["TRAIN"]["scenes"]
        zero.append(rows if low_score else {token: row for token, row in rows.items() if row["score"] == 0})
    tokens = sorted(t for t in set.intersection(*(set(r) for r in zero))
                    if not low_score or sum(table[t]["score"] for table in zero) < 2.1)
    assert len(tokens) == (722 if low_score else 232)
    queries = read(BATCH / "resources/nav-queries.json")
    cases = {token: {"query": queries[by_token[token]["query"]], "scoring": by_token[token],
                     "scores": dict(zip(map(str, SEEDS), (rows[token] for rows in zero), strict=True)),
                     "predictions": {}} for token in tokens}
    index = FORMAL / "accepted/v2/index"
    source = Path(read(index / "acceptance.json")["predictions_root"])
    groups = defaultdict(dict)
    with gzip.open(index / "samples.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["token"] in cases and row["model"] == "rl" and "TRAIN" in row["splits"]:
                path = (source / row["file"]).resolve()
                assert path.is_relative_to(FORMAL / "nav-inference/v1-train")
                groups[path][row["line"]] = row
    for path, lines in groups.items():
        assert sha256(path) == read(path.parent / "COMPLETE.json")["sha256"][path.name]
        with gzip.open(path, "rt") as stream:
            for i, line in enumerate(stream):
                if i not in lines:
                    continue
                row = json.loads(line)
                item = lines[i]
                token, seed = row["token"], str(row["seed"])
                target = cases[token]
                assert row["sample_id"] == item["sample_id"] and row["query"] == target["scoring"]["query"]
                assert seed not in target["predictions"]
                target["predictions"][seed] = {"file": str(path), "line": i, "sample_id": row["sample_id"]}
    assert all(set(row["predictions"]) == set(map(str, SEEDS)) for row in cases.values())
    for token, case in cases.items():
        write(output / "cases" / f"{token}.json", case)
    # Cases adjacent in a log stay with the same reviewer when possible.
    ordered = sorted(cases, key=lambda t: (by_token[t]["log_name"], cases[t]["query"]["frame_index"], t))
    for i in range(8):
        write(output / "assignments" / f"{i+1}.json", ordered[len(ordered)*i//8:len(ordered)*(i+1)//8])
    write(output / "population.json", {"count": len(cases), "main_seed": MAIN_SEED, "seeds": SEEDS,
                                     "score": "PDMS", "tokens": sorted(cases)})
    print(f"Indexed {len(cases)} TRAIN scenes, {len(cases)*len(SEEDS)} predictions, {len(groups)} source shards.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--below70", action="store_true")
    main(parser.parse_args().below70)
