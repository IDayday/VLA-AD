"""Check raw-map alignment, image times and one-to-one independent log identity."""

from collections import Counter
import sys

import numpy as np

from data import INPUT, OUTPUT, PACKAGE, RAW, read, save, sha

sys.path.insert(0,str(PACKAGE/"env/engine-deps"))
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree


def map_index(location):
    path=RAW/"maps/expansion"/(location+".json")
    m=read(path)
    nodes={r["token"]:(r["x"],r["y"]) for r in m["node"]}
    polygons={r["token"]:r for r in m["polygon"]}
    def coordinates(tokens):
        return [nodes[t] for t in tokens]
    drivable=[]
    for area in m["drivable_area"]:
        for token in area["polygon_tokens"]:
            record=polygons[token]
            poly=Polygon(coordinates(record["exterior_node_tokens"]),
                         [coordinates(h["node_tokens"]) for h in record["holes"]])
            drivable.append(poly)
    return STRtree(drivable),{"map_sha256":sha(path),"version":m["version"],"drivable_polygons":len(drivable)}


def main():
    roster=read(INPUT/"roster.json")
    rows=[r for split in ("development","confirmation") for r in read(INPUT/(split+"-visual.json"))["cases"]]
    assert len(rows)==len({r["recording"] for r in rows})==30
    assert not (set(roster["excluded_log_tokens"]) & {r["recording"] for r in rows})
    lo={}
    covers={}
    for location in sorted({r["city"] for r in rows}):
        index,receipt=map_index(location)
        lo[location]=receipt
        for row in [r for r in rows if r["city"]==location]:
            q=Point(row["ego"]["absolute_rear_axle"][:2])
            covers[row["token"]]=len(index.query(q,predicate="intersects"))>0
    coords=[(r["city"],np.array(r["ego"]["absolute_rear_axle"][:2])) for r in rows]
    dist=[np.linalg.norm(a-b) for i,(city,a) in enumerate(coords) for loc,b in coords[i+1:] if city==loc]
    times=[s["slot_us"]-s["exposure_us"] for r in rows for shots in r["images"].values() for s in shots]
    max_pose=max(r["lidar_pose_audit"]["can_lidar_distance_m"] for r in rows)
    max_yaw=max(r["lidar_pose_audit"]["can_lidar_yaw_error_rad"] for r in rows)
    metrics={"roster_sha256":sha(INPUT/"roster.json"),"unique_logs":len(rows),"view_frames":len(times),
             "cities":dict(Counter(r["city"] for r in rows)),"minimum_pairwise_anchor_distance_same_map_m":min(dist),
             "excluded_historical_logs":len(roster["excluded_log_tokens"]),
             "min_distance_to_sampled_historical_tracks_m":min(r["nearest_old_sampled_track_m"] for r in roster["cases"]),
             "max_exposure_lag_ms":max(times)/1000,"min_exposure_lag_ms":min(times)/1000,
             "max_CAN_official_LiDAR_discrepancy_m":max_pose,"max_CAN_official_LiDAR_discrepancy_rad":max_yaw,
             "drivable_at_anchor_count":sum(covers.values()),"drivable_at_anchor":covers,"maps":lo}
    save(OUTPUT/"input-audit.json",metrics)
    print({k:m for k,m in metrics.items() if k not in ("maps","drivable_at_anchor")})


if __name__=="__main__":
    main()
