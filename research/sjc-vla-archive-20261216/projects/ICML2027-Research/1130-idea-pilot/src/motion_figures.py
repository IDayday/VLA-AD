"""Scientific figures from the recorded native RGB and audited per-state experiments."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image,ImageDraw,ImageFont

TASK=Path(__file__).resolve().parents[1]
ASSETS=TASK.parent/"doc/work-output/1130-idea-pilot/assets"
CASE="m-36ad052f32ae-middle"
FONT=Path("/mnt/workspace/latex-tools/texlive/2026/texmf-dist/fonts/opentype/public/fandol")


def font(size,bold=False):
    return ImageFont.truetype(str(FONT/("FandolHei-Bold.otf" if bold else "FandolHei-Regular.otf")),size)


def imagery():
    ASSETS.mkdir(parents=True,exist_ok=True)
    folder=TASK/"inputs/world-motion/rendered"/CASE
    receipt=json.loads((folder/"RENDER.json").read_text())
    times=[e["time_us"] for e in receipt["exposures"]]
    with zipfile.ZipFile(folder/"frames.zip") as archive:
        panels={w:[Image.open(BytesIO(archive.read(f"{w}/CAM_FRONT/{t}.png"))).convert("RGB") for t in times]
                for w in ("slow","fast")}
    if not np.array_equal(np.asarray(panels["slow"][-1]),np.asarray(panels["fast"][-1])):
        raise ValueError("The two focal views are not identical")
    panels["slow"][-1].save(ASSETS/"waymo-focal.jpg",quality=92)
    # A common fixed crop contains the actual lead vehicle at every exposure.
    crop=(245,167,573,349)
    panel_w,panel_h=306,170
    left,top,margin=144,65,12
    sheet=Image.new("RGB",(left+4*panel_w+5*margin,top+2*panel_h+3*margin),(248,249,246))
    draw=ImageDraw.Draw(sheet)
    for col,ts in enumerate(times):
        x=left+(col+1)*margin+col*panel_w
        label="当前帧" if col==3 else f"{(ts-times[-1])/1e6:+.1f} 秒"
        draw.text((x+panel_w/2,top/2),label,font=font(23,col==3),fill=(30,54,55),anchor="mm")
    for row,(w,description) in enumerate((("slow","慢速前车"),("fast","快速前车"))):
        y=top+margin+row*(panel_h+margin)
        draw.text((left/2,y+panel_h/2-13),description,font=font(23,True),fill=(27,61,59),anchor="mm")
        draw.text((left/2,y+panel_h/2+18),f"{receipt['actor_speed_m_s'][w]:g} m/s",
                  font=font(20),fill=(76,93,91),anchor="mm")
        for col,im in enumerate(panels[w]):
            x=left+(col+1)*margin+col*panel_w
            cropped=im.crop(crop)
            cropped.save(ASSETS/f"waymo-{w}-{col}.jpg",quality=92)
            sheet.paste(cropped.resize((panel_w,panel_h),Image.Resampling.LANCZOS),(x,y))
    sheet.save(ASSETS/"motion-twins-filmstrip.png",optimize=True)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    imagery()
