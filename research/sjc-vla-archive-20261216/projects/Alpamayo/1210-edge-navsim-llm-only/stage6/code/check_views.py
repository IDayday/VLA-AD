"""Verify the actual JPEG stream for all five physical cameras and four history frames."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
from io import BytesIO
import os
import pickle
import time
from pathlib import Path

import numpy as np
from PIL import Image
from source_data import ROOT, SIM_ROOT, load_candidates, read, write, retry, digest

CAMERAS=("CAM_F0","CAM_L0","CAM_R0","CAM_L2","CAM_R2")
LIST=ROOT/"data/view-check.json"


def prepare():
    import pandas as pd
    df=pd.read_pickle(ROOT/"work/derived.pkl")
    rows=load_candidates()
    assert df.child.to_list()==[r[2] for r in rows]
    entries=[[rows[i],df.source_sha.at[i],float(df.speed.at[i])] for i in df.index[df.quality_ok]]
    write(LIST,entries)
    print(len(entries),digest(LIST))


def inspect(item):
    row,expected,speed=item
    _,part,child,filename,_,_=row
    binary=retry((SIM_ROOT/"navsim_logs"/part/filename).read_bytes)
    if sha256(binary).hexdigest()!=expected:
        raise ValueError(f"Label changed for {child}")
    frames=pickle.loads(binary)
    root=SIM_ROOT/"sensor_blobs"/part
    flags=set()
    seen=set()
    fingerprint=sha256()
    bytes_read=0
    minimum_contrast=255
    max_blank=0
    for camera in CAMERAS:
        codes=set()
        for frame in frames[:4]:
            info=frame["cams"][camera]
            path=Path(info["data_path"])
            if path.is_absolute() or ".." in path.parts or path in seen:
                raise ValueError(f"Invalid view reference {path}")
            seen.add(path)
            buf=retry((root/path).read_bytes)
            bytes_read+=len(buf)
            code=sha256(buf).digest()
            codes.add(code)
            fingerprint.update(code)
            if buf[-2:]!=b"\xff\xd9":
                flags.add("jpeg_end")
            try:
                with Image.open(BytesIO(buf)) as im:
                    width,height=im.size
                    if width<640 or height<360 or im.mode!="RGB":
                        flags.add("format")
                    if camera=="CAM_F0":
                        focal=float(info["cam_intrinsic"][0][0])
                        if not 0<round(2*focal*np.tan(np.pi/12))<=width:
                            flags.add("tele_crop")
                    # JPEG scaled IDCT still decodes the complete entropy stream.
                    im.draft("RGB",(width//8,height//8))
                    im.load()
                    luminance=np.asarray(im.convert("L"))
            except (OSError,ValueError):
                flags.add("decode")
                continue
            contrast=float(luminance.std())
            blank=float(np.mean((luminance<=4)|(luminance>=251)))
            minimum_contrast=min(minimum_contrast,contrast)
            max_blank=max(max_blank,blank)
            if contrast<5 or blank>.85:
                flags.add("blank")
        if speed>2 and len(codes)==1:
            flags.add("frozen_view")
    return dict(child=child,images=len(seen),flags=sorted(flags),image_sha=fingerprint.hexdigest(),
                min_contrast=round(minimum_contrast,3),max_blank=round(max_blank,5),bytes=bytes_read)


def block(args):
    i,items=args
    dest=ROOT/"work/images"/f"{i:05}.json"
    if dest.exists():
        rows=read(dest)
        assert [r["child"] for r in rows]==[item[0][2] for item in items]
    else:
        rows=[inspect(item) for item in items]
        write(dest,rows)
    return len(rows),sum(bool(r["flags"]) for r in rows),sum(r["bytes"] for r in rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if args.prepare:
        prepare()
    elif args.smoke:
        for item in read(LIST)[::28000]:
            print(inspect(item))
    else:
        entries=read(LIST)
        tasks=[(i,entries[j:j+32]) for i,j in enumerate(range(0,len(entries),32)) if i%args.shards==args.shard]
        count=bad=size=0
        start=time.monotonic()
        sha=digest(LIST)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(block,job) for job in tasks]
            for j,future in enumerate(as_completed(futures),1):
                n,invalid,total=future.result()
                count+=n
                bad+=invalid
                size+=total
                if j==1 or j%25==0 or j==len(tasks):
                    status=dict(completed=count,flagged=bad,images=count*20,bytes=size,blocks=j,
                                seconds=time.monotonic()-start,node=os.uname().nodename,
                                roster_sha=sha,code=digest(Path(__file__)),time=time.time())
                    write(ROOT/"work/images"/f"progress-{args.shard}.json",status)
                    print(status,flush=True)
