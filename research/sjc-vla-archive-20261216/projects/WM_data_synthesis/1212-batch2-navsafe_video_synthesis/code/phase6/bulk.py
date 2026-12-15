"""Use the verified reference library and screen robot contact regions before batch rendering."""
import numpy as np
from PIL import Image

import prepare
from prepare import REC, TASK, WORK, read, stable

REPAIR=prepare.repair
BLOCKED=set()


def ground_visible(meta, index, times):
    greens = []
    for frame in times:
        x,y,u,v=meta["projection_xyxy"][index][frame]
        if v>=479 or u-x<7:
            continue
        height=min(12,max(3,(v-y)//5))
        with Image.open(meta["files"][frame]) as image:
            rgb=np.asarray(image.convert("RGB").resize((832,480),Image.Resampling.BICUBIC)
                .crop((x,max(0,v-height),u,min(480,v+height))),dtype=np.int16)
        red,green,blue=rgb.transpose(2,0,1)
        greens.append(float(((green-red>15)&(green-blue>12)).mean()))
    return bool(greens) and float(np.median(greens))<.45


def bulk_repair(row,case,quality):
    if row["sample_id"] in BLOCKED:
        raise ValueError("source contact was not validated in an earlier draft")
    result=REPAIR(row,case,quality)
    cat=row["category"]
    if cat=="R-2":
        refs=read(REC/"rear-reference-bank.json")
        assert refs["status"]=="PASS"
        eligible=[p for p in refs["references"] if p["session"]!=case["session"]]
        ref=eligible[int(stable(row["sample_id"]),16)%len(eligible)]
        for cam,view in zip(result["cameras"],result["views"],strict=True):
            if view["pose"]!="rear":
                continue
            target=next(o for o in cam["objects"] if o["track_id"]==view["target"])
            target.update(reference_path=ref["path"],reference_sha256=ref["sha256"])
    if cat=="R-3":
        visible=[]
        for view in result["views"]:
            meta=read(TASK/"data/staged"/row["sample_id"]/f"{view['camera']}.json")
            visible.append(ground_visible(meta,view["target_index"],view["frames"]))
        if not any(visible):
            raise ValueError("foreground overlap near intended ground contact")
    return result


if __name__=="__main__":
    for proof in (WORK/"preflight").glob("draft-*/ground-screen.json"):
        BLOCKED.update(r["sample_id"] for r in read(proof)["rows"] if r["decision"]=="CHECK")
    prepare.repair=bulk_repair
    prepare.main()

