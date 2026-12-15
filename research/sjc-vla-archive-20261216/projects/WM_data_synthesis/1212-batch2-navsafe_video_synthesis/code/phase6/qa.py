"""Assemble repaired six-view clips and verify the visible motion before training."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from prepare import REC, TASK, TIMES, WORK, area, digest, read, stable, write


def link(source, target):
    if not target.exists():
        target.symlink_to(source)
    assert target.resolve(strict=True) == source.resolve(strict=True)


def assemble(batch, workers):
    root = WORK / batch
    rows = read(root/"ready.json")["episodes"]
    assert digest(root/"episodes.jsonl")==read(root/"ready.json")["manifest_sha256"]
    outputs = root/"collected"
    outputs.mkdir(exist_ok=True)
    cases = {x["sample_id"]:x for x in read(root/"labels.json")}
    for row in rows:
        case = cases[row["sample_id"]]
        import json
        assert stable(json.dumps(case["poses_local"])) == row["label_sha256"]
        for view in row["views"] + row["retained"]:
            old = Path(view["old"])
            key = old.stem
            src = root/"run/rendered"/f"{key}.json"
            changed = view in row["views"]
            if changed and not src.is_file() and batch=="pilot":
                src = root/"dsw-rendered"/f"{key}.json"
            if not changed:
                src = old
            assert src.is_file() and read(src)["sample_id"]==key
            before, after = read(old),read(src)
            if changed:
                assert all(before[k]==after[k] for k in ("steps","seed","edited_frames"))
                assert all(before["load"][k]==after["load"][k] for k in ("checkpoint","contract_sha256","architecture"))
            assert digest(src.with_suffix(".mp4")) == after["video_sha256"]
            for path in (src,src.with_suffix(".mp4"),src.with_suffix("")):
                link(path,outputs/path.name)
    train = root/"assembled/pack/train"
    if not (train/"index/assembly.json").exists():
        subprocess.run(["bash","code/run.sh","build_training",str(root/"labels.json"),str(outputs),
                        str(train),"--workers",str(workers)], cwd=TASK,check=True)
    subprocess.run(["bash","code/run.sh","verify_index",str(train/"index"),str(root/"decode.json"),
                    "--workers",str(min(4,workers))],cwd=TASK,check=True)
    proof = read(root/"decode.json")
    assert proof["status"]=="PASS"
    write(root/"assembled.json",dict(status="PASS",decoded=proof["count"],manifest=str(train/"index/manifest.json"),
                                      manifest_sha256=digest(train/"index/manifest.json")))


def setup(batch):
    root = WORK / batch
    sys.path.insert(0,str(TASK/"code/phase4"))
    import focus
    import pixels
    import track
    import vision
    pixels.ROOT = track.ROOT = root/"assembled"
    pixels.OUT = root/"pixels"
    focus.WORK = track.WORK = vision.WORK = root
    return pixels,track,vision,focus


def camera_board(root, row, view, pixels):
    from PIL import Image
    sid, cam = row["sample_id"], view["camera"]
    index = root/"assembled/pack/train/index/pixels"/sid
    meta = read(TASK/"data/staged"/sid/f"{cam}.json")
    board = Image.new("RGB",(896,704),pixels.GRAY)
    for i,t in enumerate(TIMES):
        box = meta["projection_xyxy"][view["target_index"]][t]
        if area(box)<160:
            continue
        with Image.open(meta["files"][t]) as image:
            raw = image.convert("RGB").resize((832,480),Image.Resampling.BICUBIC)
        with Image.open(index/f"{cam}-{i}.png") as image:
            edit = image.convert("RGB")
        for y,source in ((0,raw),(160,edit)):
            board.paste(pixels.tile(source,[box],224,160),(224*i,y))
        if t==view["frames"][-1]:
            board.paste(edit.resize((448,256)),(0,320))
            board.paste(raw.resize((448,256)),(448,320))
    key = f"{sid}--{cam}"
    path = root/"pixels"/key/"board.jpg"
    path.parent.mkdir(parents=True,exist_ok=True)
    board.save(path,quality=93)
    return dict(sample_id=key)


def check_category(row, idx, signals, flow, focus):
    target = row["target"]
    metrics = read(idx/"pixels"/row["sample_id"]/"metrics.json")
    signal = next(a for a in signals["actors"] if a["track"]==target)
    motion = next(a for a in flow["actors"] if a["track"]==target)
    visible = next(a for a in metrics["actors"] if a["track"]==target)
    reasons = []
    primary = [r for r in visible["evidence"] if r["primary"]]
    passing_pixels = [r for r in primary if r["fraction"]>=.14 and r["independent"]>=.4]
    if len({r["t"] for r in passing_pixels})<2:
        reasons.append("target_not_independently_visible")
    if min(signal["temporal"],default=1)<.55 or (signal["paired"] and median(signal["paired"])<.43):
        reasons.append("temporal_or_camera_inconsistency")
    if motion["pairs"] and median(a["in_target"] for a in motion["pairs"])<.5:
        reasons.append("motion_outside_projected_region")
    cat = row["category"]
    expect_class = "cyclist" if cat=="R-2" else "robot" if cat=="R-3" else "vehicle"
    if signal["top"]!=signal["expected"] and signal["margin"]<-.8:
        reasons.append("feature_class_conflict")
    if cat=="R-3" and median(r["bottom"] for r in primary)<.18:
        reasons.append("weak_contact_evidence")
    answers = {}
    for view in row["views"]:
        name = view["camera"]
        description = focus[f"{row['sample_id']}--{name}"]
        answers[name] = description
        if not description or description["object"]!=expect_class:
            reasons.append(f"{name}_missing_or_ambiguous_class")
        if cat!="R-3" and (not description or description["view"]!=view["pose"]):
            reasons.append(f"{name}_ambiguous_direction")
    reference_camera = metrics["cameras"][0]
    initial = next((x for x in row["views"] if x["camera"]==reference_camera),None)
    if initial and cat!="R-3" and initial["pose"] in ("front","rear"):
        wrong = median(signal["frontal"]) * (1 if initial["pose"]=="rear" else -1)
        if wrong>.45:
            reasons.append("feature_direction_conflict")
    return dict(sample_id=row["sample_id"],category=cat,decision="CHECK" if reasons else "RETAIN",
                reasons=reasons,answers=answers,features=signal,flow=motion["pairs"])


def audit(batch, workers):
    root = WORK / batch
    assembled = read(root/"assembled.json")
    assert digest(assembled["manifest"]) == assembled["manifest_sha256"]
    accepted = {r["sample_id"] for r in read(assembled["manifest"])}
    rows = [r for r in read(root/"ready.json")["episodes"] if r["sample_id"] in accepted]
    sources = [dict(r["source"],shard="pack") for r in rows]
    pixels, track, vision, focus = setup(batch)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(pixels.extract,sources))
        motions = list(pool.map(track.check,sources))
    by_view = [camera_board(root,r,v,pixels) for r in rows for v in r["views"]]
    feat_root, focus_root = root/"features",root/"focus"
    if not all((feat_root/f"{r['sample_id']}.json").exists() for r in sources):
        vision.run(sources,feat_root,6)
    if not all((focus_root/f"{r['sample_id']}.json").exists() for r in by_view):
        focus.run(by_view,focus_root,6)
    descriptions = {r["sample_id"]:read(focus_root/f"{r['sample_id']}.json")["description"] for r in by_view}
    results = [check_category(row,root,read(feat_root/f"{row['sample_id']}.json"),flow,descriptions)
               for row,flow in zip(rows,motions,strict=True)]
    write(root/"audit.json",dict(status="PASS", n=len(results),counts=Counter(r["decision"] for r in results),rows=results))
    print({k:v for k,v in read(root/"audit.json").items() if k!="rows"},flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=("assemble","audit"))
    p.add_argument("batch")
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    {"assemble":assemble,"audit":audit}[args.action](args.batch,args.workers)

