"""Find sharp delivery-robot references with agreement across the existing quality checks."""
from PIL import Image, ImageDraw, ImageOps

from prepare import PREV, REC, TASK, WORK, digest, lines, read, write


def build():
    old=TASK/read(PREV/"freeze.json")["source"]/"quality"
    source={r["sample_id"]:r for r in lines(TASK/"work/phase4/screen.jsonl")}
    donors=[]
    for row in lines(PREV/"review.jsonl"):
        if row["category"]!="R-3" or row["final"]!="RETAIN" or (row.get("qwen") or {}).get("object")!="robot":
            continue
        sid=row["sample_id"]
        case=source[sid]
        signal,=case["signals"]
        if signal["new_top"]!="robot" or signal["margin"]<.3 or signal["min_temporal"]<.65:
            continue
        actors=read(TASK/"work/phase4/pixels"/sid/"metrics.json")["actors"]
        good=[e for actor in actors for e in actor["evidence"]
              if e["area"]>=450 and e["independent"]>=.8 and e["bottom"]>=.20 and e["fraction"]>=.35]
        if not good:
            continue
        evidence=max(good,key=lambda e:e["area"])
        donors.append((case,row,evidence))
    records=[]
    seen=set()
    for case,row,e in sorted(donors,key=lambda x:-x[2]["area"]):
        sid=row["sample_id"]
        if case["session"] in seen:
            continue
        seen.add(case["session"])
        camera,frame=e["camera"],e["t"]
        image=old/row["shard"]/"train/index/pixels"/sid/f"{camera}-{(frame-44)//4}.png"
        x,y,u,v=e["box"]
        output=WORK/"references"/f"{sid}-robot.png"
        with Image.open(image) as im:
            im.convert("RGB").crop((max(0,x-4),max(0,y-4),min(im.width,u+4),min(im.height,v+4))).save(output)
        records.append(dict(sample_id=sid,session=case["session"],camera=camera,frame=frame,
                            path=str(output),sha256=digest(output),source_sha256=digest(image)))
        if len(records)==6:
            break
    if records:
        sheet=Image.new("RGB",(len(records)*170,178),"#eef1ef")
        draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(records):
            with Image.open(r["path"]) as image:
                sheet.paste(ImageOps.pad(image,(165,152),color="#dde3df"),(i*170,18))
            draw.text((i*170+3,4),r["sample_id"][:14],fill="black")
        sheet.save(REC/"robot-reference-review.jpg",quality=92)
    write(REC/"robot-reference-bank.json",dict(status="PASS" if records else "EMPTY",references=records))
    print(len(records))


if __name__=="__main__":
    build()

