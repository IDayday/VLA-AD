"""Measure path-support and final-distance changes of the executed whole-clock transplant."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
def run(name):
    folder=ROOT/"logs/hug"/name
    accepted=json.loads((folder/"acceptance.json").read_bytes())
    assert accepted["complete"]
    rows=[]
    for ep in accepted["receipts"]:
        if ep["case"]["arm"]!="ba":continue
        path=Path(ep["episode"])/"factor-plans.jsonl"
        changes=[]; visits=[]; beyond5=[]; first=[]
        for line in path.read_text().splitlines():
            obs=json.loads(line)
            series=[]
            for k in ('il','rl'):
                xy=np.asarray(obs[k])[4::5,:2]
                if xy.shape!=(10,2):raise ValueError("Missing fifth second")
                series.append(np.cumsum(np.linalg.norm(np.diff(xy,axis=0,prepend=np.zeros((1,2))),axis=1)))
            a,b=series
            changes.append(float(a[7]-b[7]))
            visits.append(int((a[:8]>b[7]+1e-8).sum()))
            beyond5.append(bool(a[7]>b[9]+1e-8))
            first.append(bool(a[0]>b[7]+1e-8))
        if len(changes)!=ep["frames"]:raise ValueError("Trace frame count mismatch")
        rows.append(dict(scenario=ep["case"]["scenario_id"],n=len(changes),changes=changes,visits=visits,beyond5=beyond5,first=first))
    changes=np.concatenate([r["changes"] for r in rows]);knots=np.concatenate([r["visits"] for r in rows]);out5=np.concatenate([r["beyond5"] for r in rows])
    summary=dict(episodes=len(rows),replans=len(changes),queries=int(len(changes)*8),queries_beyond_native_four_seconds=int(knots.sum()),
                 decisions_with_tangent=int((knots>0).sum()),first_knot_beyond_four_seconds=int(sum(sum(r["first"]) for r in rows)),
                 decisions_with_end_beyond_five_seconds=int(out5.sum()),mean_budget_difference_m=float(changes.mean()),
                 median_budget_difference_m=float(np.median(changes)),median_excess_when_positive_m=float(np.median(changes[knots>0])),
                 p95_excess_when_positive_m=float(np.quantile(changes[knots>0],.95)),max_excess_m=float(changes.max()),
                 median_episode_fraction_with_tangent=float(np.median([(np.array(r["visits"])>0).mean() for r in rows])))
    out=ROOT/"results/hug"/(name+"-whole-clock-support.json")
    out.write_text(json.dumps(summary,indent=2)+"\n");print(name,summary)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run");run(p.parse_args().run)
