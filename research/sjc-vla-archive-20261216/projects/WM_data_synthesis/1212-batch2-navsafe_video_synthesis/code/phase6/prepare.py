"""Select diverse repairs and build camera-specific conditions from the frozen video corpus."""
import argparse
from collections import Counter, defaultdict, deque
from copy import deepcopy
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

TASK = Path(__file__).resolve().parents[2]
WORK = TASK / "work/phase6"
REC = TASK / "records/phase6"
PREV = TASK / "records/phase4"
TRAIN = TASK / "work/phase5/index"
CROSS = {"C-2", "C-5", "V-2"}
PILOT = {"R-2": 12, "C-7": 8, "R-3": 6, "C-2": 3, "C-5": 2, "V-2": 1}
TOTAL = {"R-2": 160, "C-7": 70, "R-3": 30, "C-2": 20, "C-5": 10, "V-2": 10}
TIMES = (44, 48, 52, 56)
DIR = {"rear": "back and rear end are visible", "front": "front end faces the camera",
       "left": "front end points to the left of the image", "right": "front end points to the right of the image"}
DIRECTION_FLAGS = {"rider_front", "rider_direction", "vehicle_reversed", "vehicle_direction"}


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    with Path(path).open() as stream:
        return list(map(json.loads, stream))


def digest(path):
    with Path(path).open("rb") as stream:
        import hashlib
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value, jsonl=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    if jsonl:
        temp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in value))
    else:
        temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def stable(value):
    return sha256(("phase6:20261122:" + value).encode()).hexdigest()


def area(box):
    x, y, u, v = box
    return max(0, u - x) * max(0, v - y)


def order(entries):
    groups = defaultdict(list)
    for row in sorted(entries, key=lambda r: (r["priority"], stable(r["sample_id"]))):
        groups[(row["priority"], row["city"], row["behavior"])].append(row)
    for priority in sorted({key[0] for key in groups}):
        batches = [deque(v) for k, v in sorted(groups.items()) if k[0] == priority]
        while any(batches):
            yield from (q.popleft() for q in batches if q)


def catalog():
    tokens = {entry["row"][0] for n in range(1, 5) for entry in read(TRAIN / f"epoch-{n}.json")}
    assert len(tokens) == 20990
    deny = set(read(TASK / "records/source-inventory.json")["forbidden_sessions"]["NAVSAFE"])
    release = {r["sample_id"]: r for r in lines(TASK / "work/phase3/release/combined.jsonl")}
    population = lines(TASK / "records/phase3/video-audit/population.jsonl")
    with (PREV / "disposition.csv").open(encoding="utf-8-sig") as stream:
        reviewed = {r["样本ID"]: r for r in csv.DictReader(stream)}
    groups = defaultdict(list)
    for row in population:
        cat, sid = row["category"], row["sample_id"]
        decision = reviewed[sid]
        if cat not in PILOT or decision["最终分组"] not in {"CHECK", "ISOLATE"}:
            continue
        case = release[sid]
        if case["token"] in tokens or case["session"] in deny:
            continue
        why = decision["自动原因"]
        if cat == "R-2" and why not in DIRECTION_FLAGS:
            continue
        weak = why not in DIRECTION_FLAGS if cat != "R-3" else why == "no_second_read"
        left = cat == "C-2" and case["event"].get("ego_turn_deg",0) <= 20
        groups[cat].append(dict(row,priority=int(weak)+2*int(left),reason=why,decision=decision["最终分组"]))
    return {cat:list(order(rows)) for cat,rows in groups.items()}, release


def expected(actor, meta, root_transform, frames, t0):
    knots = np.asarray(actor["waypoints"])
    origin = root_transform[:2, 3]
    yaw0 = np.arctan2(root_transform[1, 0], root_transform[0, 0])
    rotation = np.array([[np.cos(yaw0), -np.sin(yaw0)], [np.sin(yaw0), np.cos(yaw0)]])
    result = []
    for t in frames:
        sec = (meta["capture_us"][t] - t0) / 1e6
        xy = np.array([np.interp(sec,knots[:,0],knots[:,axis]) for axis in (1,2)])
        theta = yaw0 + np.interp(sec,knots[:,0],np.unwrap(knots[:,3]))
        direction = np.array([np.cos(theta),np.sin(theta)])
        transform = np.asarray(meta["transforms"][t])
        ray = origin + rotation @ xy - transform[:2,3]
        dot = direction @ ray / max(.01,np.linalg.norm(ray))
        pose = "rear" if dot >= .67 else "front" if dot <= -.67 else (
            "right" if direction @ transform[:2,0] > 0 else "left")
        result.append(pose)
    return result


def choose_reference(cat, pose, sid):
    bank = TASK / "inputs/extension-assets/train"
    if cat == "R-2":
        if pose == "rear":
            choices = ["R-2-9409d8b87be35191.png", "R-2-7eb092d4e6bd5338.png"]
            return TASK / "work/phase4/condition-test" / choices[int(stable(sid),16)%2]
        if pose != "front":
            base = bank / "rider_0.png"
        else:
            return None
    elif pose == "front":
        return bank / "front_0.png"
    elif pose in {"left", "right"}:
        base = bank / "side_0.png"
    else:
        return None
    if pose == "left":
        return base
    mirror = WORK / "references" / (base.stem + "-right.png")
    if not mirror.is_file():
        mirror.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(base) as im:
            ImageOps.mirror(im).save(mirror)
    return mirror


def captions(cat, pose):
    if cat == "R-2":
        view = {"rear":"Follow the cyclist from behind, facing away in the same direction as the car.",
                "front":"The cyclist faces the camera along the indicated trajectory.",
                "left":"A side view with the front wheel and handlebars on the left.",
                "right":"A side view with the front wheel and handlebars on the right."}[pose]
        return f"One cyclist pedals on two wheels along the indicated path on the road. {view}"
    if cat == "R-3":
        return ("One small wheeled parcel delivery robot, a rigid rectangular compartment above a low wheelbase. "
                "All wheels roll in contact with the pavement, with a short contact shadow below. The box stays visible.")
    motion = ("A silver sedan drives in the opposing lane toward the ego car." if cat == "C-7" else
              "A silver sedan follows its marked path through the intersection.")
    return f"{motion} Its {DIR[pose]}. All four tires stay on the road."


def repair(row, case, quality):
    sid, cat = row["sample_id"], row["category"]
    affected = [a for a in case["actors"] if a["category"] in (
        {"bicycle"} if cat == "R-2" else {"vehicle"}) and a["motion"] == "waypoints"]
    if cat == "R-3":
        affected = [a for a in case["actors"] if a["category"] in {"robot", "delivery_robot"}]
        if not affected:
            affected = [a for a in case["actors"] if "robot" in a["ref"]]
    if len(affected) != 1:
        raise ValueError("one identifiable target required")
    actor, = affected
    track = actor["id"]
    j = case["actors"].index(actor)
    base = TASK / "data/staged" / sid
    central = read(base / "CAM_F0.json")
    root_transform = np.asarray(central["transforms"][56]) @ np.linalg.inv(central["lens_to_ego"])
    if abs(central["capture_us"][56]-case["t0_us"]) > 112000:
        raise ValueError("source capture gap")
    renders, kept, views = [], [], []
    for cam in row["cameras"]:
        ident = f"{sid}--{cam}"
        path = (quality / row["shard"] / "collected" / f"{ident}.json").resolve(strict=True)
        proof = read(path)
        episode = path.parent.parent / "episodes" / sid
        manifests = [p for p in episode.glob("*.jsonl") if digest(p)==proof["manifest_sha256"]]
        if len(manifests)!=1:
            raise ValueError("cannot bind the original camera to its condition manifest")
        manifest, = manifests
        old, = [r for r in lines(manifest) if r["sample_id"] == ident]
        assert proof["steps"] == 30 and proof["seed"] == 1212
        meta = read(base / f"{cam}.json")
        frames = [t for t in TIMES if area(meta["projection_xyxy"][j][t]) >= 160]
        item = dict(camera=cam, old=str(path), manifest=str(manifest), frames=frames)
        if len(frames) < 2:
            kept.append(item)
            continue
        cam_row = deepcopy(old)
        obj, = [a for a in cam_row["objects"] if a["track_id"] == track]
        if cat == "R-3":
            pose, poses = "na", ["na"] * len(frames)
            ref = None
        else:
            poses = expected(actor,meta,root_transform,frames,case["t0_us"])
            pose,n = Counter(poses).most_common(1)[0]
            ref = choose_reference(cat,pose,sid)
            if n < len(frames)-1 or ref is None:
                raise ValueError("direction needs a dedicated view")
        if ref is not None:
            obj.pop("reference_crop_xyxy",None)
            obj.update(reference_path=str(ref),reference_sha256=digest(ref))
        text = captions(cat,pose)
        obj["caption"] = text
        prefix = "Real footage from a moving car. Preserve the road, markings, original lighting and traffic."
        cam_row["global_caption"] = " ".join([prefix, *(a["caption"] for a in cam_row["objects"])])
        assert digest(Path(cam_row["source_frames"])) == cam_row["source_frames_sha256"]
        renders.append(cam_row)
        views.append(dict(item,poses=poses,pose=pose,target=track,target_index=j))
    if not renders:
        raise ValueError("target has insufficient training visibility")
    return dict(sample_id=sid, category=cat, source=row, token=case["token"], target=track,
                cameras=renders, views=views, retained=kept, label_sha256=stable(json.dumps(case["poses_local"])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("batch")
    p.add_argument("--quotas",type=Path)
    args = p.parse_args()
    dest = WORK / args.batch
    if (dest / "ready.json").exists():
        print(read(dest / "ready.json"))
        return
    quotas = read(args.quotas) if args.quotas else PILOT
    groups, release = catalog()
    used = [r for ready in WORK.glob("*/ready.json") for r in read(ready)["episodes"]]
    banned_ids = {r["sample_id"] for r in used}
    banned_tokens = {r["token"] for r in used}
    quality = TASK / read(PREV / "freeze.json")["source"] / "quality"
    rows, rejected, log_count = [], Counter(), Counter()
    for cat, quota in quotas.items():
        chosen = 0
        for row in groups[cat]:
            sid = row["sample_id"]
            case = release[sid]
            if sid in banned_ids or case["token"] in banned_tokens or log_count[case["session"]] >= 2:
                continue
            try:
                item = repair(row,case,quality)
            except (ValueError, FileNotFoundError) as exc:
                rejected[(cat,str(exc).split(":")[0])] += 1
                continue
            banned_tokens.add(case["token"])
            log_count[case["session"]] += 1
            rows.append(item)
            chosen += 1
            if chosen == quota:
                break
    assert rows and len(rows) + len(used) <= 500
    write(dest / "episodes.jsonl",rows,jsonl=True)
    write(dest / "labels.json",[release[x["sample_id"]] for x in rows])
    write(dest / "ready.json",dict(status="PASS", episodes=rows, counts=Counter(r["category"] for r in rows),
          requested=quotas, candidates={c:len(v) for c,v in groups.items()},
          cameras=sum(len(row["cameras"]) for row in rows), rejections={f"{c} {s}":n for (c,s),n in rejected.items()},
          manifest_sha256=digest(dest/"episodes.jsonl")))
    print({k:v for k,v in read(dest/"ready.json").items() if k!="episodes"})


if __name__ == "__main__":
    main()

