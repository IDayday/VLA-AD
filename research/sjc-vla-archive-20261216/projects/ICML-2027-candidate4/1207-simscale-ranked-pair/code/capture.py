"""Capture real SimScale histories, pseudo-expert controls, and W4S supervision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

POOL_LIB = "/mnt/workspace/compute-pool"

from source import CAMERAS, COHORT, DATASET, HOME, ORIGINAL, read, write


ROOT = HOME / "results/simscale-capture"
W4S_CAMS = {"cam_f0", "cam_b0", "cam_l0", "cam_r0"}


def rows(shard, mode):
    if mode=="smoke":
        return read(COHORT/"shard-00.json")[:2]
    if mode=="gate":
        return read(COHORT/"shard-00.json")[:32]
    return read(COHORT/f"shard-{shard:02}.json")


def observed(row):
    file = Path(row["raw_path"])
    with file.open("rb") as stream:
        clip = pickle.load(stream)
    windows = clip[:12]
    if len(windows)!=12 or clip[3]["log_token"]!=row["child"] or clip[3]["log_name"]!=file.stem:
        raise ValueError(f"Incorrect SimScale sample identity: {file}")
    cadence = np.diff([s["timestamp"] for s in windows])
    if np.any(np.abs(cadence - 500_000)>50_000):
        raise ValueError(f"Nonstandard 2 Hz clock: {file}")
    recorded = {**row, "token":clip[3]["token"]}
    return recorded, windows


def camera_files(row, windows, cameras):
    for frame in windows[:4]:
        for name in cameras:
            data = frame["cams"][name]["data_path"]
            relative = Path(data)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Camera outside source history: {data}")
            if not (Path(row["sensor_root"])/relative).is_file():
                raise FileNotFoundError(str(Path(row["sensor_root"])/relative))


def teacher_inputs(row, sensor, input_type, *, frames, image_hashes=False):
    camera_root = Path(row["sensor_root"])
    if not camera_root.is_relative_to(DATASET/"sensor_blobs") or not Path(row["raw_path"]).is_relative_to(DATASET/"navsim_logs"):
        raise ValueError("World4Scorer capture expects only the signed training histories")
    fields = ("data_path","sensor2lidar_rotation","sensor2lidar_translation","cam_intrinsic","distortion")
    states = ("ego2global_translation","ego2global_rotation","ego_dynamic_state","driving_command")
    own = []
    for i, frame in enumerate(frames[:4]):
        visible = sensor.get_sensors_at_iteration(i)
        if set(visible) != (W4S_CAMS if i==3 else set()):
            raise ValueError("Changed the original World4Scorer four-camera contract")
        camera = {}
        for name in frame["cams"]:
            spec = frame["cams"][name]
            relative = Path(spec["data_path"]) if spec and name.lower() in visible else None
            if relative is not None and (relative.is_absolute() or ".." in relative.parts or not (camera_root/relative).is_file()):
                raise FileNotFoundError(f"Missing training view {name}: {row['id']}")
            camera[name] = {k:spec[k] for k in fields} if relative else {}
        own.append({**{k:frame[k] for k in states},"lidar_path":"","cams":camera})
    return input_type.from_scene_dict_list(own,camera_root,4,sensor), {}, []


def capture_features(batch, extractor, geometry):
    result = []
    relative_poses, prompt_and_aux = geometry
    for row, clip in batch:
        camera_files(row, clip, CAMERAS)
        packet = extractor.prepare(row)
        _, slots, offsets = packet
        if len(slots)!=22 or max(offsets)!=0:
            raise ValueError(f"Noncausal G2 input at {row['id']}")
        features = extractor.forward(packet)
        demonstration = relative_poses(clip[3:12],0)[1:]
        _, aux = prompt_and_aux({"raw_states":clip[:4], "token":row["token"]})
        if demonstration.shape!=(8,3) or not np.isfinite(demonstration).all() or not np.isfinite(aux).all():
            raise ValueError(f"Failed SimScale pseudo-expert trajectory: {row['id']}")
        result.append({"z":features["z"],"q":features["query"],"aux":aux,"gt":demonstration})
    return {key:np.stack([row[key] for row in result]) for key in result[0]}


def part_root(kind, mode, shard):
    return ROOT / kind / (f"shard-{shard:02}" if mode=="full" else mode)


def worker(kind, mode, shard, rank, world):
    import torch

    if torch.cuda.device_count()!=1:
        raise ValueError("Each capture lane must have one granted PPU")
    torch.set_num_threads(1)
    root = part_root(kind,mode,shard)
    root.mkdir(exist_ok=True,parents=True)
    all_rows = rows(shard,mode)
    accepted = root / f"rank-{rank:02}.json"
    if accepted.is_file():
        if read(accepted)["program_sha256"]!=digest(Path(__file__)):
            raise ValueError("Existing capture uses a different program")
        return
    indices = np.arange(rank,len(all_rows),world)
    files, skipped = {}, {}
    if kind=="features":
        sys.path[:0] = [str(ORIGINAL/"src/edge_backbone"),str(ORIGINAL/"src")]
        from sft import SFTFeatures
        from features_online import relative_poses,prompt_and_aux
        actor = SFTFeatures()
    else:
        sys.path[:0] = [str(ORIGINAL/"src/edge_world"),str(ORIGINAL/"src")]
        import teacher
        teacher.observed_inputs = teacher_inputs
        actor = teacher.initialise("cuda")
    for start in range(0,len(indices),32):
        ids = indices[start:start+32]
        path = root / f"rank-{rank:02}-{start:05}.npz"
        completed = path.with_suffix(".json")
        if completed.is_file():
            signed = read(completed)
            if signed["array_sha256"]!=digest(path) or signed["program_sha256"]!=digest(Path(__file__)):
                raise ValueError("Changed completed aligned capture block")
            files[path.name] = signed["array_sha256"]
            skipped.update(signed["unavailable"])
            continue
        valid, bad = [], {}
        batches = []
        for i in ids:
            try:
                row, clip = observed(all_rows[i])
                if kind=="features":
                    camera_files(row,clip,CAMERAS)
                else:
                    maps=clip[3]["cams"]
                    for cam in W4S_CAMS:
                        spec=maps[cam.upper()]
                        if not (Path(row["sensor_root"])/spec["data_path"]).is_file():
                            raise FileNotFoundError(f"{cam}: {row['id']}")
            except FileNotFoundError as err:
                bad[str(int(i))] = str(err)
                continue
            valid.append(i)
            batches.append((row,clip))
        with torch.inference_mode():
            if not batches:
                got = {}
            elif kind=="features":
                got = capture_features(batches,actor,(relative_poses,prompt_and_aux))
            else:
                # The original teacher uses its own exact four-camera preprocessing.
                real_frames = {row["raw_path"]:clip for row,clip in batches}
                previous = teacher.frames
                teacher.frames = real_frames.__getitem__
                try:
                    parts = [teacher.forward([row for row,_ in batches[k:k+4]],actor,"cuda",verify=mode!="full")[0]
                             for k in range(0,len(batches),4)]
                    got = {key:np.concatenate([one[key] for one in parts]) for key in parts[0]}
                finally:
                    teacher.frames = previous
        temporary = path.with_suffix(".pending")
        with temporary.open("wb") as stream:
            np.savez(stream,ids=np.asarray(valid,dtype=np.int64),keys=np.array([all_rows[i]["id"] for i in valid]),**got)
        temporary.replace(path)
        doc = {"array_sha256":digest(path),"program_sha256":digest(Path(__file__)),"unavailable":bad}
        write(completed, doc)
        files[path.name] = doc["array_sha256"]
        skipped.update(bad)
        print(kind,rank,min(start+len(ids),len(indices)),len(indices),len(skipped),flush=True)
    write(accepted,{"rank":rank,"attempted":len(indices),"valid":len(indices)-len(skipped),"unavailable":skipped,
                    "device_uuid":str(torch.cuda.get_device_properties(0).uuid),"files":files,
                    "program_sha256":digest(Path(__file__))})


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def launch(kind, mode, shard):
    import torch

    n=1 if mode=="smoke" else 16
    visible=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
    if len(set(visible))!=n or torch.cuda.device_count()!=n:
        raise ValueError(f"Expected {n} allocated PPUs")
    root=part_root(kind,mode,shard)
    root.mkdir(exist_ok=True,parents=True)

    def lane(rank):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=visible[rank],OMP_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
        isolated=(root/f"rank-{rank:02}-cache")
        isolated.mkdir(exist_ok=True)
        for key in ("HF_MODULES_CACHE","TORCHINDUCTOR_CACHE_DIR","TRITON_CACHE_DIR","MPLCONFIGDIR","XDG_CACHE_HOME"):
            env[key]=str(isolated/key.lower())
        with (root/f"rank-{rank:02}.log").open("ab") as log:
            subprocess.run([sys.executable,"-Bu",__file__,"worker",kind,mode,"--shard",str(shard),
                            "--rank",str(rank),"--world",str(n)],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)

    def progress():
        if "COMPUTE_POOL_RUN_DIR" not in os.environ:
            return
        sys.path.insert(0,POOL_LIB)
        from poollib.monitor import progress as publish_progress
        complete=sum(1 for _ in root.glob("rank-*-*.json"))
        planned=sum((len(rows(shard,mode)[rank::n])+31)//32 for rank in range(n))
        publish_progress(min(complete,planned),planned,"capture-"+kind)

    from concurrent.futures import wait
    with ThreadPoolExecutor(n) as pool:
        pending={pool.submit(lane,rank) for rank in range(n)}
        while pending:
            arrived,pending=wait(pending,timeout=60)
            for future in arrived:
                future.result()
            if mode=="full":
                progress()
    receipts=[read(root/f"rank-{rank:02}.json") for rank in range(n)]
    count=len(rows(shard,mode))
    assert sum(row["attempted"] for row in receipts)==count
    if not mode=="full":
        assert len({row["device_uuid"] for row in receipts})==n
    write(root/"complete.json",{"attempted":count,"usable":sum(q["valid"] for q in receipts),
          "kind":kind,"shard":shard,"mode":mode,
          "rank_receipts":{str(rank):digest(root/f"rank-{rank:02}.json") for rank in range(n)} })


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("launch","worker"))
    parser.add_argument("kind",choices=("features","teacher"))
    parser.add_argument("mode",choices=("smoke","gate","full"))
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--rank",type=int,default=0)
    parser.add_argument("--world",type=int,default=1)
    args=parser.parse_args()
    if args.action=="launch":
        launch(args.kind,args.mode,args.shard)
    else:
        worker(args.kind,args.mode,args.shard,args.rank,args.world)
