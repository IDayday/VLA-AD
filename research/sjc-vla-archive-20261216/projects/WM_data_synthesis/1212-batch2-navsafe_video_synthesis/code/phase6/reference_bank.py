"""Build a larger rear-view reference library from independently confirmed training clips."""
from collections import defaultdict
from pathlib import Path

from PIL import Image
import numpy as np

from prepare import PREV, REC, TASK, WORK, area, digest, lines, read, stable, write


def rear_views():
    review=lines(PREV/"review.jsonl")
    previous=TASK/read(PREV/"freeze.json")["source"]/"quality"
    population={r["sample_id"]:r for r in lines(TASK/"records/phase3/video-audit/population.jsonl")}
    groups=defaultdict(list)
    for row in review:
        sid=row["sample_id"]
        if (row["category"]!="R-2" or row["final"]!="RETAIN" or
                row["qwen"].get("view")!="rear" or row["super_view"]!="rear"):
            continue
        proof=read(TASK/"work/phase4/pixels"/sid/"metrics.json")
        cam=proof["cameras"][0]
        choices=[v for a in proof["actors"] for v in a["evidence"]
                 if v["camera"]==cam and v["area"]>=1500 and v["independent"]>=.8]
        if not choices:
            continue
        evidence=max(choices,key=lambda v:v["area"])
        t=evidence["t"]
        frame=previous/row["shard"]/"train/index/pixels"/sid/f"{cam}-{(t-44)//4}.png"
        x,y,u,v=evidence["box"]
        with Image.open(frame) as im:
            patch=im.convert("RGB").crop((max(0,x-4),max(0,y-4),min(im.width,u+4),min(im.height,v+4)))
        h=np.asarray(patch.convert("HSV"))
        y0,y1=round(.2*len(h)),round(.52*len(h))
        x0,x1=round(.25*h.shape[1]),round(.75*h.shape[1])
        colors=h[y0:y1,x0:x1]
        vivid=colors[:,:,1]>72
        group=int(np.median(colors[:,:,0][vivid]))//48 if vivid.mean()>.18 else -1
        groups[group].append(dict(sample_id=sid,source_log=population[sid]["source_log"],
             session=population[sid]["source_log"].rsplit("_",2)[0],camera=cam,frame=t,crop=patch,
             city=population[sid]["city"],area=area(evidence["box"]),color_group=group,
             source_sha256=digest(frame)))
    return groups


def build():
    groups=rear_views()
    selected=[]
    used=set()
    for values in groups.values():
        values.sort(key=lambda r:(-r["area"],stable(r["sample_id"])))
    limit=12
    while len(selected)<limit and any(groups.values()):
        for key,values in sorted(groups.items()):
            if not values or len(selected)>=limit:
                continue
            entry=values.pop(0)
            if entry["session"] in used:
                continue
            used.add(entry["session"])
            photo=WORK/"references"/(entry["sample_id"]+"-rear.png")
            photo.parent.mkdir(parents=True,exist_ok=True)
            entry.pop("crop").save(photo)
            selected.append(dict(entry,path=str(photo),sha256=digest(photo)))
    assert len(selected)>=4
    write(REC/"rear-reference-bank.json",dict(status="PASS", references=selected))
    print("reference bank",len(selected),"cities",len({r["city"] for r in selected}))


if __name__=="__main__":
    build()

