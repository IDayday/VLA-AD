"""Research-side export from published counts only. No server execution."""
import csv
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys


def groups(d, stage, sub):
    rows = defaultdict(list)
    for r in d["counts"]:
        if r["stage"]==stage and r["stratum"]==sub and r["n"]:
            rows[r["log"]].append(r)
    return rows


def mean(rows,k):
    return statistics.mean(statistics.mean(r["sums"][k]/r["n"] for r in log)
                           for log in rows.values())


def readout(f):
    with gzip.open(f) as stream:
        d=json.load(stream)
    live=groups(d,"live","all")
    alt=groups(d,"alt_live","witnessed_primary_and_backup")
    joint=groups(d,"joint","multi")
    audit=groups(d,"audit","multi")
    def rate(x):
        return round(100*x,5)
    row=dict(panel=d["panel"],arm=d["arm"],epoch=d["epoch"],logs=len(live),
             frames=sum(v[0]["n"] for v in live.values()))
    for stage,t,fields in [("live",live,"S W W90 F progress"),
                            ("alt",alt,"S W90 changed actually_allowed feasible_allowed"),
                            ("multi",joint,"C_g_W C_g_W90 repeat_g_W90 any2_W90"),
                            ("forced",audit,"W W90 S90")]:
        for k in fields.split():
            row[stage+"_"+k]=rate(mean(t,k)) if t else ""
    row["old_W90_retained"]=(rate(mean(audit,"W90_kept")/mean(audit,"W90_old"))
                           if audit and d["epoch"] else "")
    return row


def main(p):
    files=list((p/"noisemap32-results/data").glob("node-*/seed901931/evaluation/*/*/*.json.gz"))
    files+=list((p/"noisemap34-results/seed901931").glob("evaluation/*/G*/*.json.gz"))
    seen={}
    for f in sorted(files):
        x=readout(f)
        seen.setdefault((x["panel"], x["arm"],x["epoch"]),x)
    writer=csv.DictWriter(sys.stdout,fieldnames=list(next(iter(seen.values()))),lineterminator="\n")
    writer.writeheader()
    for i in sorted(seen):
        writer.writerow(seen[i])


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1])
