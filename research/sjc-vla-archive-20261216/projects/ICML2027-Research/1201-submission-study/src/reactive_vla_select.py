"""Freeze initially eligible paired camera--reactive recordings without loading future scores."""
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import math
from pathlib import Path
import sqlite3

import numpy as np

from study_common import TASK, digest, load, save

DB_ROOT=Path("/mnt/data/nuplan-full/full_root/splits")
NAV=TASK/"inputs/native/navtest-fresh"
DEST=TASK/"inputs/reactive-vla"
CONTRACT=TASK/"notes/reactive-vla-paired.md"
SALT="paired-reactive-vla-1201-v1"
PREVIOUS=("inputs/engine-dev.json","inputs/engine-test24-sealed.json","inputs/engine-stress8-sealed.json",
          "inputs/engine-stress-heldout.json","inputs/native/nuplan-camera-smoke-scenarios.json")


def hashed(value):
    return sha256((SALT+"|"+value).encode()).hexdigest()


def initial(case,db,source):
    token=case["token"]
    donor=load(source)
    if donor["recording"]!=case["session"] or donor["token"]!=token or len(donor["actions"])!=10:
        raise ValueError("Native prediction anchor or menu changed")
    origin=donor["observation"]["published_timestamps_us"][-1]
    if max(np.asarray(donor["observation"]["camera_timestamps_us"]).ravel())>origin:
        raise ValueError("A camera observation postdates the decision")
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as conn:
        conn.row_factory=sqlite3.Row
        frame=conn.execute("""SELECT l.timestamp,e.x,e.y,e.qw,e.qx,e.qy,e.qz,e.vx,e.vy
                            FROM lidar_pc l JOIN ego_pose e ON e.token=l.ego_pose_token WHERE l.token=?""",
                           (bytes.fromhex(token),)).fetchone()
        if frame is None or frame["timestamp"]!=origin:
            raise ValueError("Native raw image history and nuPlan token/timestamp differ")
        low,high=conn.execute("SELECT min(timestamp),max(timestamp) FROM lidar_pc").fetchone()
        if origin-low<2_000_000 or high-origin<5_500_000:
            return None,"insufficient_context"
        city,=conn.execute("SELECT map_version FROM log").fetchone()
        yaw=math.atan2(2*(frame["qw"]*frame["qz"]+frame["qx"]*frame["qy"]),1-2*(frame["qy"]**2+frame["qz"]**2))
        actors=conn.execute("""SELECT lower(hex(b.track_token)) AS track,b.x,b.y,b.yaw,b.vx,b.vy
              FROM lidar_box b JOIN track t ON t.token=b.track_token JOIN category c ON c.token=t.category_token
              WHERE b.lidar_pc_token=? AND c.name='vehicle'""",(bytes.fromhex(token),)).fetchall()
        if len(actors)<2:return None,"fewer_than_two_vehicles"
        candidates=[]
        for actor in actors:
            if actor["vx"] is None or actor["vy"] is None:continue
            speed=math.hypot(actor["vx"],actor["vy"])
            dx,dy=actor["x"]-frame["x"],actor["y"]-frame["y"]
            lon=dx*math.cos(yaw)+dy*math.sin(yaw)
            lat=-dx*math.sin(yaw)+dy*math.cos(yaw)
            if 5<=lon<=45 and abs(lat)<=2.5 and abs(math.remainder(actor["yaw"]-yaw,2*math.pi))<=math.radians(25) and 0<=speed<=20:
                candidates.append((lon,actor["track"],speed))
        if not candidates:return None,"no_initial_lead"
        distance,lead,speed=min(candidates)
        availability=conn.execute("""SELECT l.timestamp, EXISTS(SELECT 1 FROM lidar_box b WHERE
                 b.lidar_pc_token=l.token AND b.track_token=?) AS present
                 FROM lidar_pc l WHERE l.timestamp>=? ORDER BY l.timestamp LIMIT 21""",(bytes.fromhex(lead),origin)).fetchall()
        timestamps=[r["timestamp"] for r in availability]
        if (len(timestamps)!=21 or timestamps[0]!=origin or max(np.diff(timestamps))>75_000
                or not all(r["present"] for r in availability[::2])):
            return None,"lead_input_coverage"
    paths=np.asarray([a["submitted_trajectory"] for a in donor["actions"]], dtype=np.float64)
    if paths.shape!=(10,8,3) or not np.isfinite(paths).all() or [a["candidate_index"] for a in donor["actions"]]!=list(range(10)):
        raise ValueError("Submitted candidate shape/order invalid")
    return dict(db=str(db),recording=case["session"],token=token,timestamp_us=origin,city=city,scene=case["scene"],
                lead_distance=float(distance),leader=lead,lead_speed=float(speed),initial_vehicle_count=len(actors),
                ego_speed=math.hypot(frame["vx"],frame["vy"]),same_lane_rear=[],source_prediction=str(source.relative_to(TASK)),
                source_sha256=digest(source),public_progress=paths[:,-1,0].tolist(),
                unique_submissions=len({q.tobytes() for q in paths})),None


def freeze(split,lookup,previous):
    src=NAV/(split+".json")
    all_cases=load(src)["cases"]
    logs=defaultdict(list)
    for c in all_cases:logs[c["session"]].append(c)
    source_root=TASK/"results/native"/("navtest-locked" if split=="locked" else "navtest-dlc-check")/"inference"
    accepted=source_root/"ACCEPTED.json"
    if not accepted.is_file():raise ValueError("Source predictions lack their formal integrity receipt")
    rows=[];excluded={};reasons=Counter();tried=0
    for name,records in sorted(logs.items()):
        if name in previous:
            excluded[name]="previous_reactive_recording"
            continue
        for r in sorted(records,key=lambda a:hashed(a["token"])):
            tried+=1
            path=lookup[r["query"]["log_name"]]
            row,error=initial(r,path,source_root/"infer"/(r["token"]+".json"))
            if error:
                reasons[error]+=1
                continue
            rows.append(row)
            break
        else:excluded[name]="no_eligible_anchor"
    rows.sort(key=lambda r:hashed(r["token"]))
    result=dict(split=split,source_manifest=digest(src),source_accepted=digest(accepted),
                contract_sha256=digest(CONTRACT),code_sha256=digest(__file__),salt=SALT,
                source_cases=len(all_cases),source_recordings=len(logs),attempted_initial_screen=tried,
                rejected_anchor_reasons=dict(reasons),excluded_recordings=excluded,scenarios=rows)
    save(DEST/(split+".json"),result,immutable=True)
    print(split,len(rows),"of",len(logs),"recordings",dict(Counter(excluded.values())),dict(reasons),flush=True)


if __name__=="__main__":
    previous={r["recording"] for name in PREVIOUS for r in load(TASK/name)["scenarios"]}
    files={p.stem:p for part in ("trainval","test") for p in (DB_ROOT/part).glob("*.db")}
    for split in ("engineering","locked"):freeze(split,files,previous)
