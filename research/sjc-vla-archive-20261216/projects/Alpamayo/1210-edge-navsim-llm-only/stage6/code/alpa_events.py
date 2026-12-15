"""Export per-rollout timing from the official AlpaSim time series (use alpasim-common)."""
from pathlib import Path
import polars as pl
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
panel=ROOT.parent/"stage4/alpasim-handoff/complete-final"
data=pl.read_parquet(panel/"scores/plain/metrics_unprocessed.parquet")
print(data.group_by("name").agg(pl.col("valid").sum(),pl.col("values").mean()).sort("name"))
data=data.filter(pl.col("valid")).with_columns(pl.col("timestamps_us").cast(pl.Int64))
wide=data.pivot(index=["scene_key","timestamps_us","rollout_id"],on="name",values="values",aggregate_function="max")
wide=wide.sort("scene_key","timestamps_us")
metrics=json.loads((panel/"paired-scores.json").read_text())
assert len(metrics["pairs"])==875 and metrics["seed"]==20261121
scores={r["clip"]:r["scores"]["plain"] for r in metrics["pairs"]}
rows=[]
for item in wide.partition_by("scene_key"):
    token=item["scene_key"][0].split("@")[0]
    outcome=scores[token]
    assert item["rollout_id"][0].endswith(outcome["rollout_uuid"])
    t=(item["timestamps_us"].to_numpy()-item["timestamps_us"][0])*1e-6
    def values(field):
        return item[field].to_numpy()
    def start(key):
        hits=t[values(key)>.5]
        return float(hits.min()) if len(hits) else None
    triggers={key:start(key) for key in ("offroad","collision_any","left_corridor_laterally","wrong_lane","img_is_black")}
    event=min([x for k,x in triggers.items() if k in ("offroad","collision_any") and x is not None]+[t.max()])
    def median(key,lo,hi):
        v=values(key)
        x=v[(t>=lo)&(t<=hi)&np.isfinite(v)]
        return float(np.median(x)) if len(x) else None
    traveled=values("dist_traveled_m")
    speed=np.diff(traveled)/np.diff(t)
    valid=(t[1:]>=.5)&(t[1:]<=1.5)&np.isfinite(speed)
    rows.append(dict(token=token,score=outcome["scene_score"],fault=outcome["at_fault"],**triggers,
                     window_end=event,duration=t.max(),distance_m=outcome["distance_m"],
                     lateral_before=median("lateral_dist_to_gt_trajectory",event-1,event),
                     lateral_earlier=median("lateral_dist_to_gt_trajectory",event-3,event-2),
                     plan_gap=median("plan_deviation",event-1,event),
                     near=median("min_distance_to_obstacle_m",event-2,event-.5),
                     boundary=median("min_distance_to_lane_boundary_m",event-2,event-.5),
                     initial_speed=float(np.median(speed[valid])) if valid.any() else None))
assert len(rows)==len(set(x["token"] for x in rows))==875
pl.DataFrame(rows,infer_schema_length=None).write_csv(ROOT/"work/alpa.csv")
print("rows",len(rows))
