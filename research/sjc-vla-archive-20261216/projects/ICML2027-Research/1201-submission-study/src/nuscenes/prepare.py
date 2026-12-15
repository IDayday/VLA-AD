"""Prepare causal visual inputs, separately from the annotated future geometry."""

import argparse
from collections import defaultdict
import json
import re

import numpy as np
from PIL import Image

from data import INPUT, RAW, SLOTS, TABLE, VIEWS, can, key, objects, read, save, sha, yaw


SAMPLE = re.compile(rb'"sample_token": "([0-9a-f]{32})"')
TOKEN = re.compile(rb'"token": "([0-9a-f]{32})"')


def lookup(records, field="token"):
    return {row[field]:row for row in records}


def selected_table(table, interested, marker):
    allowed = {name.encode() for name in interested}
    for data in objects(TABLE / (table+".json")):
        found = marker.search(data)
        if found is None:
            raise ValueError(f"Missing index in {table}")
        if found[1] in allowed:
            yield json.loads(data)


def history(case):
    ts = case["timestamp_us"]
    points = [r for r in can(case["scene"],"pose") if ts-1650000 <= r["utime"] <= ts]
    times = np.array([r["utime"] for r in points])
    slots = ts+np.arange(-1500000,1,100000)
    assert len(times)>16 and times[0]<=slots[0] and ts-times[-1]<=35000
    assert np.all(np.diff(times)>0) and np.diff(times).max()<70000
    raw = np.c_[np.array([r["pos"][:2] for r in points]), np.unwrap(yaw([r["orientation"] for r in points])),
                np.array([r["vel"][:2] for r in points]), np.array([r["accel"][:2] for r in points])]
    curve = np.column_stack([np.interp(slots-ts,times-ts,column) for column in raw.T])
    x,y,heading = curve[-1,:3]
    c,s = np.cos(heading),np.sin(heading)
    trajectory = np.c_[(curve[:,:2]-[x,y])@np.array([[c,-s],[s,c]]), np.angle(np.exp(1j*(curve[:,2]-heading)))]
    return {"absolute_rear_axle":[x,y,heading],"history":trajectory.tolist(),"velocity":curve[:,3:5].tolist(),
            "acceleration":curve[:,5:7].tolist(),"ego_history_offsets_us":(slots-ts).tolist(),
            "CAN_timestamps_us":times.tolist(),"anchor_pose_lag_us":int(ts-times[-1]),
            "endpoint_convention":"latest past CAN sample held to anchor; no post-anchor measurement"}


def media():
    roster = read(INPUT/"roster.json")["cases"]
    selected = {token for r in roster for token in r["history_keys"]}
    owner = {t:r["token"] for r in roster for t in r["history_keys"]}
    sensors = lookup(read(TABLE/"sensor.json"))
    calibrated = lookup(read(TABLE/"calibrated_sensor.json"))
    streams = defaultdict(list)
    anchors = {}
    for row in selected_table("sample_data",selected,SAMPLE):
        owner_id = owner[row["sample_token"]]
        channel = sensors[calibrated[row["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        if channel in VIEWS.values():
            streams[owner_id,channel].append(row)
        if channel=="LIDAR_TOP" and row["is_key_frame"] and row["sample_token"]==owner_id:
            anchors[owner_id] = row
    actual_poses = {r["token"]:r for r in selected_table("ego_pose", {
        row["ego_pose_token"] for row in anchors.values()},TOKEN)}
    cases = []
    for source in roster:
        token,ts = source["token"],source["timestamp_us"]
        ego = history(source)
        images = {}
        calibration = {}
        for slot_name,channel in VIEWS.items():
            candidates = sorted(streams[token,channel],key=lambda r:r["timestamp"])
            shots = []
            for offset in SLOTS:
                clock = ts + offset
                eligible = [r for r in candidates if r["timestamp"]<=clock]
                if not eligible or clock-eligible[-1]["timestamp"]>125000:
                    raise ValueError(f"Missing causal image {token} {channel} {offset}")
                row = eligible[-1]
                path = RAW / row["filename"]
                with Image.open(path) as image:
                    width,height=image.size
                    image.verify()
                assert [width,height]==[row["width"],row["height"]]
                cal=calibrated[row["calibrated_sensor_token"]]
                calibration[row["calibrated_sensor_token"]] = {k:cal[k] for k in ("translation","rotation","camera_intrinsic")}
                shots.append({"source_channel":channel,"slot_us":clock,"exposure_us":row["timestamp"],
                              "local_path":str(path),"relative_path":row["filename"],"sample_data_token":row["token"],
                              "calibration_token":row["calibrated_sensor_token"],"width":width,"height":height,
                              "sha256":sha(path)})
            if len({r["sample_data_token"] for r in shots})!=4:
                raise ValueError(f"Repeated input {token}/{channel}")
            images[slot_name]=shots
        lidar=anchors[token]
        official=actual_poses[lidar["ego_pose_token"]]
        gap=np.linalg.norm(np.asarray(ego["absolute_rear_axle"][:2])-official["translation"][:2])
        ang=float(abs(np.angle(np.exp(1j*(ego["absolute_rear_axle"][2]-yaw(official["rotation"]))))))
        if abs(lidar["timestamp"]-ts)>20000 or gap>.70 or ang>.04:
            raise ValueError(f"CAN/LiDAR anchor mismatch at {token}: {gap} m, {ang} rad")
        cases.append({k:source[k] for k in ("token","recording","scene","city","timestamp_us","split","route")}
                     | {"images":images,"calibration":calibration,"image_offsets_us":list(SLOTS),"ego":ego,
                        "lidar_pose_audit":{"timestamp_us":lidar["timestamp"],"sample_data_token":lidar["token"],
                            "can_lidar_distance_m":float(gap),"can_lidar_yaw_error_rad":ang},
                        "action_seeds":[int(key("action",token,i)[:8],16) for i in range(3)],
                        "text_seeds":[int(key("text",token,i)[:8],16) for i in range(2)]})
    for split in ("development","confirmation"):
        save(INPUT/(split+"-visual.json"),{"cases":[r for r in cases if r["split"]==split],
             "dataset":"nuScenes v1.0-trainval causal raw cameras and CAN histories","roster_sha256":sha(INPUT/"roster.json")})
    for r in cases[:1]:
        save(INPUT/"smoke-visual.json", {"cases":[r],"split":"development","dataset":"nuScenes one CPU case",
                                         "roster_sha256":sha(INPUT/"roster.json")})
    print("Verified",len(cases),"causal windows with 12 real images each.")


def boxes(split):
    output=INPUT/(split+"-boxes.json")
    cases=[r for r in read(INPUT/"roster.json")["cases"] if r["split"]==split]
    selected={x["token"] for r in cases for x in r["future_keys"]}
    instances=lookup(read(TABLE/"instance.json"))
    cats=lookup(read(TABLE/"category.json"))
    all_rows=defaultdict(list)
    for row in selected_table("sample_annotation",selected,SAMPLE):
        cls=cats[instances[row["instance_token"]]["category_token"]]["name"]
        all_rows[row["sample_token"]].append(
            {"instance_token":row["instance_token"],"category":cls,"annotation_token":row["token"],
             "center":row["translation"],"size_wlh":row["size"],"quaternion_wxyz":row["rotation"]})
    result={}
    for r in cases:
        result[r["token"]]=[{"timestamp_us":i["timestamp_us"],"sample_token":i["token"],
             "boxes":sorted(all_rows[i["token"]],key=lambda x:x["instance_token"])} for i in r["future_keys"]]
    save(output,{"cases":result,"roster_sha256":sha(INPUT/"roster.json"),"type":"real keyframe BEV world boxes"})
    print("Packed real annotation lookup",split,len(result),sum(map(len,all_rows.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("media","boxes"))
    p.add_argument("--split",choices=("development","confirmation"),default="development")
    opts=p.parse_args()
    if opts.task=="media": media()
    else: boxes(opts.split)
