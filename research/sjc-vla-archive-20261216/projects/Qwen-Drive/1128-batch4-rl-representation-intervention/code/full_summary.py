"""Verify complete scenario coverage and publish paired PDMS summaries."""
import csv
from datetime import datetime, timezone
import gzip
from math import isclose

from full_eval import available, blocks, load, rank_root
from full_prepare import ROOT
from prepare import MAIN, atomic, read, write
from batch_contract import sha256


def summarize_split(root, split, manifest):
    count = manifest["scenes"]
    scores = 0.0
    baseline = 0.0
    failures = rescues = harm = 0
    accum = {"failure":0.0,"success":0.0}
    deltas = {}
    seen = set()
    destination = root/f"{split.lower()}-scores.tsv.gz"
    with atomic(destination) as tmp, gzip.open(tmp,"wt",compresslevel=2) as stream:
        lines = csv.writer(stream,delimiter="\t")
        columns = None
        for part,tokens in manifest["blocks"]:
            rows = load(root/"scores"/f"{part}.json.gz")
            assert [r["token"] for r in rows] == tokens
            for record in rows:
                token = record["token"]
                assert token not in seen
                seen.add(token)
                old,new = record["baseline"],record["score"]
                assert old.keys() == new.keys()
                if columns is None:
                    columns = list(old)
                    deltas = dict.fromkeys(columns,0.0)
                    lines.writerow(["token","seed"]+[f"{side}_{k}" for side in ("baseline","intervention") for k in columns])
                lines.writerow([token,MAIN]+[side[k] for side in (old,new) for k in columns])
                for key in columns:
                    deltas[key] += new[key]-old[key]
                a,b = old["score"],new["score"]
                baseline += a
                scores += b
                if a < .7:
                    failures += 1
                    rescues += b >= .7
                    accum["failure"] += b-a
                else:
                    harm += b < .7
                    accum["success"] += b-a
    assert len(seen)==count
    baseline = 100*baseline/count
    assert isclose(baseline,manifest["baseline"],rel_tol=1e-11)
    return {"scenes":count,"baseline":baseline,"pdms":100*scores/count,"delta":100*deltas["score"]/count,
            "baseline_failures":failures,"baseline_successes":count-failures,"rescues":rescues,
            "drops_below_70":harm,"failure_delta":100*accum["failure"]/failures,
            "success_delta":100*accum["success"]/(count-failures),
            "metric_deltas":{key:100*val/count for key,val in deltas.items() if key!="score"},
            "paired_scores":destination.name,"paired_scores_sha256":sha256(destination)}


def finish(rank):
    root = rank_root(rank)
    manifest = read(ROOT/"inputs.json")
    start = read(root/"start.json")
    assert set(blocks()) == available(root,"scores") == available(root,"predictions")
    cutoff = read(ROOT/"schedule.json")["cutoff_utc"]
    assert datetime.fromisoformat(start["utc"]) < datetime.fromisoformat(cutoff)
    results = {split:summarize_split(root,split,info) for split,info in manifest["splits"].items()}
    receipt = {"status":"accepted","rank":rank,"scheme":start["scheme"],"seed":MAIN,
               "started_utc":start["utc"],"finished_utc":datetime.now(timezone.utc).isoformat(),"splits":results}
    write(root/"acceptance.json",receipt)


def rollup(state):
    schedule = read(ROOT/"schedule.json")
    rows = [read(p) for p in sorted(ROOT.glob("rank-*/acceptance.json"))]
    assert [r["rank"] for r in rows] == list(range(1,len(rows)+1))
    assert [r["scheme"] for r in rows] == schedule["schemes"][:len(rows)]
    assert all(r["status"]=="accepted" and r["seed"]==MAIN for r in rows)
    file = ROOT/"summary.tsv"
    if rows:
        with atomic(file) as tmp, tmp.open("w",encoding="utf-8") as stream:
            writer = csv.DictWriter(stream,fieldnames=["rank","scheme","split","scenes","baseline","pdms",
                "delta","baseline_failures","baseline_successes","rescues","drops_below_70","failure_delta","success_delta",
                "started_utc","finished_utc"],delimiter="\t",extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                for split,stats in row["splits"].items():
                    writer.writerow({**row,**stats,"split":split})
    receipt = {"status":state,"schemes_completed":len(rows),"seed":MAIN,"cutoff_utc":schedule["cutoff_utc"],
               "trajectories":sum(s["scenes"] for r in rows for s in r["splits"].values()),"results":rows}
    if rows:
        receipt["summary_sha256"] = sha256(file)
    write(ROOT/"rollup.json",receipt)
    return receipt
