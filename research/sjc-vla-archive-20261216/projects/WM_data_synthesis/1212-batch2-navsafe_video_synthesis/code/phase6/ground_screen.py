"""Check projected ground contact and occlusion on source images before spending render time."""
import argparse
from collections import Counter
from pathlib import Path
import re
import sys

from PIL import Image, ImageDraw, ImageOps

from prepare import REC, TASK, WORK, digest, lines, read, write

GROUND = """The left and right columns show two times in the same raw dashcam scene. Each column shows the full frame above and a zoom around the yellow markers below. The yellow bars mark the projected tire contact point of a planned object, and the rectangle marks its expected visible position. Judge the actual pixels under the markers. A point in a wall, building, planter, bushes, behind a parked vehicle, or through another solid object is blocked. Use unclear when the surface cannot be determined. A vehicle could rest on a paved traffic lane or paved drivable access. A delivery robot could rest on a visible sidewalk or paved lane.
For each panel identify the support under the yellow bars. Answer exactly two lines. Each line must choose one of road, path, blocked, unclear.
first: road/path/blocked/unclear
last: road/path/blocked/unclear"""
CHOICES={"road","path","blocked","unclear"}


def make_board(row, view, output):
    meta=read(TASK/"data/staged"/row["sample_id"]/f"{view['camera']}.json")
    fs=[view["frames"][0],view["frames"][-1]]
    target=Image.new("RGB",(900,476),"#e9eeed")
    for i,frame in enumerate(fs):
        box=meta["projection_xyxy"][view["target_index"]][frame]
        with Image.open(meta["files"][frame]) as im:
            pictured=im.convert("RGB").resize((448,258),Image.Resampling.BICUBIC)
        x0,y0,x1,y1=[round(z*s) for z,s in zip(box,(448/832,258/480,448/832,258/480))]
        draw=ImageDraw.Draw(pictured)
        draw.rectangle((x0,y0,x1,y1),outline="#ffd91a",width=2)
        for x in (x0+(x1-x0)//4,x0+3*(x1-x0)//4):
            draw.line((x-3,y1+3,x+3,y1+3),fill="#ffd91a",width=3)
        target.paste(pictured,(i*452,0))
        hx=max(44,x1-x0)
        hy=max(30,y1-y0)
        crop=pictured.crop((max(0,x0-hx),max(0,y0-hy//2),min(448,x1+hx),min(258,y1+hy)))
        zoom=ImageOps.pad(crop,(448,212),color="#4c4c4c")
        target.paste(zoom,(i*452,264))
    output.parent.mkdir(exist_ok=True,parents=True)
    target.save(output,quality=91)


def parse(text):
    bare=[line.strip().lower().rstrip(".") for line in text.splitlines() if line.strip()]
    if len(bare)==2 and set(bare)<=CHOICES:
        return bare
    out=[]
    for key in ("first","last"):
        p=re.search(r"\b"+key+r"\s*:\s*([a-z]+)",text.lower())
        out.append(p[1] if p and p[1] in CHOICES else "unclear")
    return out


def grass_likelihood(row,view):
    import numpy as np
    meta=read(TASK/"data/staged"/row["sample_id"]/f"{view['camera']}.json")
    fractions=[]
    for frame in view["frames"]:
        x,y,u,v=meta["projection_xyxy"][view["target_index"]][frame]
        height=max(4,(v-y)//5)
        with Image.open(meta["files"][frame]) as source:
            rgb=source.convert("RGB").resize((832,480),Image.Resampling.BICUBIC)
            hsv=np.asarray(rgb.crop((x,max(0,v-height),u,min(480,v+height))).convert("HSV"))
        hue,saturation=hsv[...,0],hsv[...,1]
        fractions.append(float(((hue>30)&(hue<110)&(saturation>31)).mean()))
    return round(float(np.median(fractions)),4)


def audit(infile, destination):
    rows=lines(infile)
    keys={}
    contact={}
    boards=destination/"source-boards"
    destination.mkdir(exist_ok=True,parents=True)
    for row in rows:
        if row["category"]=="R-2":
            continue
        for view in row["views"]:
            key=f"{row['sample_id']}--{view['camera']}"
            image=boards/(key+".jpg")
            if not image.exists():
                make_board(row,view,image)
            keys[key]=row
    saved={}
    checks=destination/"ground-checks"
    checks.mkdir(exist_ok=True)
    pending=[key for key in keys if not (checks/(key+".json")).is_file()]
    if pending:
        import torch
        sys.path.insert(0,str(TASK/"code/phase4"))
        from judge import load_model
        model,processor=load_model()
        msg=[dict(role="user",content=[dict(type="image"),dict(type="text",text=GROUND)])]
        template=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        for start in range(0,len(pending),6):
            selected=pending[start:start+6]
            images=[]
            for key in selected:
                with Image.open(boards/(key+".jpg")) as im:
                    images.append(im.convert("RGB"))
            data=processor(images=images,text=[template]*len(images),padding=True,return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                tokens=model.generate(**data,do_sample=False,max_new_tokens=28,use_cache=True)
            outputs=processor.batch_decode(tokens[:,data.input_ids.shape[1]:],skip_special_tokens=True)
            for key,text in zip(selected,outputs,strict=True):
                write(checks/(key+".json"),dict(text=text,surfaces=parse(text),image_sha256=digest(boards/(key+".jpg"))))
            print("GROUND_VIEW_CHECK",start+len(selected),len(pending),flush=True)
    for key in keys:
        record=read(checks/(key+".json"))
        assert record["image_sha256"]==digest(boards/(key+".jpg"))
        saved[key]=record
    final=[]
    for row in rows:
        sid=row["sample_id"]
        options={"road","path"} if row["category"]=="R-3" else {"road"}
        views={view["camera"]:saved[f"{sid}--{view['camera']}"] for view in row["views"] if row["category"]!="R-2"}
        if views:
            for view in row["views"]:
                key=f"{sid}--{view['camera']}"
                path=destination/"contact-colors"/f"{key}.json"
                if not path.exists():
                    write(path,dict(fraction=grass_likelihood(row,view)))
                contact[view["camera"]]=read(path)["fraction"]
            views={cam:dict(item,vegetation_fraction=contact[cam]) for cam,item in views.items()}
        keep=all(set(record["surfaces"])<=options and record["vegetation_fraction"]<=.70 for record in views.values())
        final.append(dict(sample_id=sid,category=row["category"],decision="PASS" if keep else "CHECK",views=views))
    write(destination/"ground-screen.json",dict(status="PASS",source_sha256=digest(infile),rows=final,
          counts=Counter(r["decision"] for r in final)))
    print("GROUND_SCREEN",len(final),Counter(r["decision"] for r in final),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    audit(a.input,a.output)

