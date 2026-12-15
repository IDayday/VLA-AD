"""Screen the current front image for extreme blur and locally scattered chromatic artifacts."""
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from hashlib import sha256
import numpy as np
from PIL import Image
from source_data import ROOT, SIM_ROOT, retry, read, frames_at, write


def metrics(buf):
    with Image.open(BytesIO(buf)) as im:
        im.draft("RGB",(480,270))
        im.load()
        rgb=np.asarray(im.convert("RGB").resize((480,270),Image.Resampling.BILINEAR),dtype=np.float32)
    # Forward road corridor, excluding the top and bottom of the rendering.
    roi=rgb[63:223,40:440,:]
    y=roi @ np.array([.299,.587,.114],np.float32)
    dx=np.diff(y,axis=1)
    dy=np.diff(y,axis=0)
    detail=np.mean(abs(dx)) + np.mean(abs(dy))
    def tile(v):
        return v.reshape(4,40,10,40).transpose(0,2,1,3)
    spread=roi.max(2)-roi.min(2)
    dominant=roi.argmax(2)
    dark=roi.max(2)<160
    saturated=(spread>=42)&dark
    mass=np.stack([tile(saturated & (dominant==k)).sum((2,3)) for k in range(3)])
    # A single colored object is not sufficient. Count co-located hues in a dark patch.
    mixed=np.prod(mass.astype(float),axis=0)**(1/3)
    chroma=roi-roi.mean(axis=2,keepdims=True)
    energy=np.sqrt((chroma**2).sum(axis=2))
    spikes=tile(np.where(dark,np.maximum(energy-22,0),0)).mean(axis=(2,3))
    # Broad support in the road corridor for red, green and blue outliers, within the same or neighboring tiles.
    wide=mass[:,:,:-1]+mass[:,:,1:]
    score=((wide.prod(axis=0))**(1/3)).max()
    diversity=np.minimum(roi-np.roll(roi,1,axis=2),roi-np.roll(roi,2,axis=2))
    vivid=tile((diversity.max(2)>32)&dark)
    magenta=.5*(roi[:,:,0]+roi[:,:,2])-roi[:,:,1]
    purple=tile((magenta>19)&dark).sum((2,3))
    green=tile((magenta< -19)&dark).sum((2,3))
    balance=np.sqrt(purple*green)
    # Opposing chromatic excursions within 20 px have low support in neutral surfaces.
    tight=0.
    for axis in (0,1):
        for offset in (2,5,10):
            other=np.roll(magenta,offset,axis=axis)
            colors=(magenta*other<0) & (abs(other)>18) & (abs(magenta)>18) & dark
            tight+=tile(colors).sum((2,3))
    return [round(float(x),5) for x in (detail, mixed.max(), score, spikes.max(), vivid.mean(),
                                        spread.mean(),balance.max(),tight.max())]


def event(r):
    row,_,_=r
    _,part,child,filename,_,_=row
    frames=frames_at(SIM_ROOT/"navsim_logs"/part/filename)
    path=SIM_ROOT/"sensor_blobs"/part/frames[3]["cams"]["CAM_F0"]["data_path"]
    buf=retry(path.read_bytes)
    return [child,sha256(buf).hexdigest(),*metrics(buf)]


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    rows=read(ROOT/"data/view-check.json")+read(ROOT/"data/single-correction-views.json")
    if args.smoke:
        ids={r["child"] for r in read(ROOT/"records/spot-checks.json") if r["selected"]}
        for r in rows:
            if r[0][2] in ids:
                result=event(r)
                print(result[0],result[2:])
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results=list(pool.map(event,rows[args.shard::args.shards],chunksize=32))
        write(ROOT/"work"/f"front-{args.shard}.json",results)
        print(len(results))
