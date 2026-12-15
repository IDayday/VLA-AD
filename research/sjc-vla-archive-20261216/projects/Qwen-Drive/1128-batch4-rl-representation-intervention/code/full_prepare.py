"""Freeze the complete v1.1 TEST and TRAIN inputs plus the exact seed references."""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from math import isclose
from pathlib import Path

from prepare import BASE, FORMAL, MAIN, WORK, atomic, compact, read, write
from batch_contract import sha256

ROOT = WORK/"full"
SPLITS = {"TEST": ("v1-test", 12146), "TRAIN": ("v1-train", 85813)}
CUTOFF = "2026-11-29T05:00:00+00:00"
BLOCK = 16


def source_predictions(chunk):
    path, selected = chunk
    references = {}
    with gzip.open(path/"predictions.jsonl.gz","rt") as stream:
        for line in stream:
            rec = json.loads(line)
            if rec["query"] in selected and rec["model"] == "rl" and rec["seed"] == MAIN:
                assert rec["query"] not in references
                assert rec["action_seed"] == MAIN
                references[rec["query"]] = compact(rec)
    assert set(references) == selected, path
    assert all({"expert_noise_sha256","processed_input_sha256","submitted_trajectory"} <= row.keys()
               for row in references.values())
    return references


def pack(path, rows):
    with atomic(path) as tmp, gzip.open(tmp,"wt",compresslevel=2) as out:
        json.dump(rows,out,separators=(",",":"),ensure_ascii=False,allow_nan=False)


def cases(root):
    inputs = BASE/"resources"
    official = FORMAL/"accepted/v1/acceptance.json"
    index = read(inputs/"nav-queries.json")
    caches = read(inputs/"nav-scoring.json")
    verified = read(official)
    assert verified["status"] == "accepted" and verified["main_seed"] == MAIN
    manifests = {}
    for split,(slug,total) in SPLITS.items():
        basefile = FORMAL/f"nav-score/{slug}/v1-{split}/summary/rl-{MAIN}.csv.gz"
        with gzip.open(basefile,"rt") as stream:
            baseline = {}
            for rec in csv.DictReader(stream):
                assert rec["model"] == "rl" and int(rec["seed"]) == MAIN and rec["token"] not in baseline
                baseline[rec["token"]] = {k:float(v) for k,v in rec.items() if k not in ("model","seed","token")}
        expected = sorted(caches[split], key=lambda r:(r["log_name"],index[r["query"]]["frame_index"]))
        tokens = {r["token"] for r in expected}
        queries = {r["query"] for r in expected}
        assert len(expected) == len(tokens) == len(queries) == total and tokens == baseline.keys()
        assert all(split in index[r["query"]]["splits"] and index[r["query"]]["token"] == r["token"]
                   for r in expected)
        official_row, = [r for r in verified["scores"]["1"][split]["rows"] if r["model"]=="rl" and r["seed"]==MAIN]
        assert isclose(100*sum(r["score"] for r in baseline.values())/total,official_row["value"])
        sources = []
        remaining = set(queries)
        for meta in sorted((FORMAL/f"nav-inference/{slug}").glob("*/COMPLETE.json")):
            current = queries.intersection(read(meta)["queries"])
            if current:
                assert current <= remaining, meta
                sources.append((meta.parent,current))
                remaining -= current
        assert not remaining
        refs = {}
        with ThreadPoolExecutor(8) as executor:
            for rows in executor.map(source_predictions,sources):
                refs.update(rows)
        assert refs.keys() == queries
        blocks = []
        for i in range(0,total,BLOCK):
            rows = []
            for info in expected[i:i+BLOCK]:
                q = info["query"]
                t = info["token"]
                rows.append({"query":index[q],"scoring":{"cache_v1":info["cache_v1"]},
                             "reference":{str(MAIN):refs[q]},"old":baseline[t]})
            part = f"{split.lower()}-{i//BLOCK:05d}"
            pack(root/"inputs"/f"{part}.json.gz",rows)
            blocks.append([part,[r["query"]["token"] for r in rows]])
        manifests[split] = {"scenes":total,"baseline":official_row["value"],"blocks":blocks,
                            "baseline_sha256":sha256(basefile)}
        print(split,total,len(blocks),official_row["value"],flush=True)
    return manifests


def main():
    ranking = read(WORK/"three-seeds.json")
    assert len(ranking)==16 and [row["rank"] for row in ranking] == list(range(1,17))
    schemes = [row["scheme"] for row in ranking]
    assert len(set(schemes)) == 16
    write(ROOT/"schedule.json",{"status":"accepted","cutoff_utc":CUTOFF,"seed":MAIN,"schemes":schemes,
                                "ranking_sha256":sha256(WORK/"three-seeds.json")})
    write(ROOT/"inputs.json",{"status":"accepted","splits":cases(ROOT),"seed":MAIN})


if __name__ == "__main__":
    main()
