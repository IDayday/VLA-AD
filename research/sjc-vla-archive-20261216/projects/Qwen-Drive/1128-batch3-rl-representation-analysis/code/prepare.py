"""Freeze the released pairs and replay inputs."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
PROJECT = TASK.parent
BATCH2 = PROJECT / "1127-batch2-rl-v1-text-correction"
SOURCE = BATCH2 / "phase4/work"
WORK = TASK / "work"
SEED = "20261122"
POSITIONS = ("mean", "period", "end", "newline")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temporary.replace(path)


def prepare():
    hashes = read(SOURCE / "delivery.json")["sha256"]
    inputs = {}
    for name in ("text-pairs.tsv", "accepted-pairs.json", "replay-index.json"):
        path = SOURCE / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == hashes[str(path)]
        inputs[name] = digest
    with (SOURCE / "text-pairs.tsv").open(newline="") as stream:
        rows = {r["scene_token"]: r for r in csv.DictReader(stream, delimiter="\t")}
    ledger, replays = (read(SOURCE / name) for name in ("accepted-pairs.json", "replay-index.json"))
    assert rows.keys() == ledger.keys() == replays.keys() and len(rows) == 156
    for token, row in rows.items():
        row["query"] = read(BATCH2 / f"phase3/work/cases/{token}.json")["query"]
        row["all_three_at_70"] = row["all_three_at_70"] == "1"
        for key in ("sentence_delta", "assistant_token_delta"):
            row[key] = int(row[key])
        row["baseline_low_seeds"] = sum(x["score"] < .70 for x in ledger[token]["baseline_scores"].values())
        trace = replays[token]
        row["input_hash"] = trace["per_seed_sha256"][SEED]["input"]
        row["turns"] = trace["turns"]
        row["positions"] = trace["positions"][SEED]
        original = trace["baseline"][SEED]
        row["original_prediction"] = original
        assert all(v == row["positions"] for v in trace["positions"].values())
    three = {t for t, r in rows.items() if r["all_three_at_70"]}
    full = {t for t, r in rows.items() if r["action_execution"] == "aligned"}
    same = {t for t, r in rows.items() if r["sentence_delta"] == 0}
    first = {t for t in three & same if rows[t]["baseline_low_seeds"] >= 2 and abs(rows[t]["assistant_token_delta"]) <= 2}
    logs = {rows[t]["driving_log"] for t in first}
    second = {t for t in three if rows[t]["driving_log"] not in logs and rows[t]["baseline_low_seeds"] == 3}
    at_most_one = {t for t, r in rows.items() if r["sentence_delta"] in (0, 1)}
    groups = [first | second, same & three, full & three, same, full, three, at_most_one, set(rows)]
    expected = [(65,57,26,39),(77,63,33,44),(78,60,37,41),(100,78,38,62),
                (105,79,41,64),(114,86,43,71),(146,110,50,96),(156,111,51,105)]
    assert (len(first), len(second)) == (33, 32)
    for group, standard in zip(groups, expected):
        failures = Counter(rows[t]["failure_class"] for t in group)
        assert (len(group), len({rows[t]["driving_log"] for t in group}), failures["A1"], failures["A2"]) == standard
    controls = {}
    for path in sorted((BATCH2 / "phase2/work/jobs").glob("*/paraphrase/inference.json")):
        token = path.parents[1].name
        case_path = BATCH2 / f"phase3/work/cases/{token}.json"
        if not case_path.is_file():
            case_path = BATCH2 / f"work/cases/{token}.json"
        case = read(case_path)
        turns = {side: read(path.parents[1] / f"{side}/inference.json")["runs"][SEED]
                 for side in ("original", "paraphrase", "target")}
        assert len({turn["processed_input_sha256"] for turn in turns.values()}) == 1
        controls[token] = {"query": case["query"], "turns": turns,
                           "driving_log": case["query"]["log_name"],
                           "input_hash": turns["original"]["processed_input_sha256"]}
    smoke = [min(rows, key=lambda t: -int(rows[t]["same_sentences_tokens_anchor"])),
             max(rows, key=lambda t: rows[t]["assistant_token_delta"])]
    write(WORK / "manifest.json", {"source_hashes": inputs, "rows": rows, "controls": controls,
                                  "groups": {str(len(g)): sorted(g) for g in groups}, "smoke": smoke})
    print(f"Frozen {len(rows)} pairs, {len(controls)} paraphrase controls; smoke {smoke}")


if __name__ == "__main__":
    prepare()
