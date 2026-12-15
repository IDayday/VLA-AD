"""Choose one unscored scene per unseen log, excluding old locations."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from data import INPUT, RAW, TABLE, can, key, read, route_command, save, yaw


def main():
    scenes = read(TABLE / "scene.json")
    logs = {r["token"]:r for r in read(TABLE / "log.json")}
    samples = defaultdict(list)
    for record in read(TABLE / "sample.json"):
        samples[record["scene_token"]].append(record)
    for rows in samples.values():
        rows.sort(key=lambda r:r["timestamp"])
    hug = {p.name for p in Path("/mnt/data/HUGSIM/scenes_ready/nuscenes").iterdir() if p.is_dir()}
    mini = {s["name"] for s in read(RAW / "v1.0-mini/scene.json")}
    smoke = {r["scene_token"] for r in read(RAW / "stage1_smoke_subset/val_2windows_64x128/manifest.json")["rows"]}
    old = [s for s in scenes if s["name"] in hug|mini or s["token"] in smoke]
    excluded = {s["log_token"] for s in old}
    old_xy = defaultdict(list)
    for scene in old:
        pose_path = RAW / "can_bus" / (scene["name"]+"_pose.json")
        if pose_path.exists():
            old_xy[logs[scene["log_token"]]["location"]].extend([r["pos"][:2] for r in read(pose_path)[::5]])
    trees = {loc:cKDTree(points) for loc,points in old_xy.items()}
    by_log = defaultdict(list)
    for scene in scenes:
        if scene["log_token"] not in excluded:
            by_log[scene["log_token"]].append(scene)
    selected = []
    skipped = Counter()
    for log_id in sorted(by_log, key=lambda x:key("log", x)):
        log = logs[log_id]
        location = log["location"]
        chosen = None
        for scene in sorted(by_log[log_id],key=lambda x:key("scene",x["token"])):
            name = scene["name"]
            try:
                pose, route = can(name,"pose"), can(name,"route")
            except FileNotFoundError:
                skipped["no_CAN_or_route"] += 1
                continue
            t = np.asarray([r["utime"] for r in pose])
            nearby = [r["xy"] for r in selected if r["city"] == location]
            rows = samples[scene["token"]]
            for i in sorted(range(5,len(rows)-9),key=lambda i:key("sample",rows[i]["token"])):
                frame = rows[i]
                ts = frame["timestamp"]
                j = np.searchsorted(t,ts,side="right")-1
                if j < 0 or ts-t[j]>35000 or t[0]>ts-1500000:
                    continue
                xy = np.asarray(pose[j]["pos"][:2])
                old_dist = float(trees[location].query(xy)[0]) if location in trees else None
                if (old_dist is not None and old_dist<75) or any(np.linalg.norm(xy-p)<75 for p in nearby):
                    continue
                try:
                    nav = route_command(route, xy,yaw(pose[j]["orientation"]))
                except ValueError:
                    continue
                chosen = dict(token=frame["token"],scene=name,scene_token=scene["token"],recording=log_id,
                              logfile=log["logfile"],city=location,timestamp_us=ts,xy=xy.tolist(),
                              nearest_old_sampled_track_m=old_dist, route=nav,ordinal=i,
                              split="development" if len(selected)<6 else "confirmation",
                              history_keys=[r["token"] for r in rows[i-5:i+2]],
                              future_keys=[{"token":r["token"],"timestamp_us":r["timestamp"]} for r in rows[i+1:i+9]])
                break
            if chosen:
                break
        if chosen:
            selected.append(chosen)
        if len(selected)==30:
            break
    if len(selected)!=30:
        raise ValueError(f"Only {len(selected)} eligible logs")
    result = {"registered_n":30,"total_trainval_scenes":len(scenes),"total_trainval_logs":len(logs),
              "excluded_log_tokens":sorted(excluded),"excluded_scene_names":sorted(s["name"] for s in old),
              "eligible_log_count":len(by_log),"skipped_during_hash_scan":dict(skipped),"cases":selected}
    save(INPUT/"roster.json",result)
    print("Frozen",Counter(r["split"] for r in selected),Counter(r["city"] for r in selected))


if __name__=="__main__":
    main()
