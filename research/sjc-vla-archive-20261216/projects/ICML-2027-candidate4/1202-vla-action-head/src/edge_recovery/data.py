"""Find time-aligned source-only SimScale pairs and bind every initial camera and ego state."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import sys
import numpy as np
T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T/"src/edge_expert_distill"))
from label import read,sha,write,arrays,TRAIN,SRC
OUT=T/"runtime/edge-source-recovery"
REG=T/"research/edge-source-recovery.md"
SOURCE=Path("/mnt/data/simscale/dataset")
SUB="synthetic_reaction_recovery_v1.0-0"
QUOTA={"fit":2048,"design":512,"confirm":512}
CAM=("CAM_F0","CAM_L0","CAM_R0","CAM_L2","CAM_R2")
def key(x):return hashlib.sha256(("source-recovery-271181:"+x).encode()).hexdigest()
@lru_cache(maxsize=6)
def rawfile(p):
    with Path(p).open("rb") as h:return pickle.load(h)
def observation(p,i):
    state=p[i];return dict(timestamp=int(state["timestamp"]),command=list(map(int,state["driving_command"])),
       speed=list(map(float,state["ego_dynamic_state"])),ego=list(map(float,state["ego2global_translation"])),
       quaternion=list(map(float,state["ego2global_rotation"])))
def image(root,fr,c):
    path=Path(root)/fr["cams"][c]["data_path"]
    if not path.is_file():raise FileNotFoundError(path)
    return path
def identify(work,full=None):
    role,log,r,child=work;folder=SOURCE/"sensor_blobs"/SUB;src=SOURCE/"navsim_logs"/SUB/(Path(r["raw_path"]).stem+"-"+child+".pkl")
    if not src.is_file():return None
    with src.open("rb") as h:s=pickle.load(h)
    if len(s)<12 or s[3]["log_token"]!=child or s[3]["log_name"]!=src.stem:return None
    data=full if full is not None else rawfile(r["raw_path"]);parent=r["frame_index"]
    if data[parent]["token"]!=r["token"]:raise ValueError("Parent input identity mismatch")
    time=int(s[3]["timestamp"]);near=min(range(max(3,parent-3),min(parent+18,len(data)-8)),key=lambda i:abs(int(data[i]["timestamp"])-time),default=None)
    if near is None or abs(int(data[near]["timestamp"])-time)>40000:return None
    clean=data[near-3:near+9];derived=s[:12]
    for ff in (clean,derived):
        if len(ff)!=12 or np.any(np.abs(np.diff([x["timestamp"] for x in ff])-500000)>50000):return None
    try:
        for hh,root in ((clean,r["sensor_root"]),(derived,folder)):
            for frame in hh[:4]:
                for c in CAM:image(root,frame,c)
        clean_photo=sha(image(r["sensor_root"],clean[3],"CAM_F0"));other=sha(image(folder,derived[3],"CAM_F0"))
    except FileNotFoundError:return None
    if clean_photo==other:return None
    a,b=observation(clean,3),observation(derived,3)
    off=float(np.linalg.norm(np.array(a["ego"][:2])-b["ego"][:2]))
    if not np.isfinite(off):return None
    return dict(role=role,parent=r["token"],child=child,source_family=SUB,recording=log,at_us=time,offset_m=off,clock_delta_us=int(clean[3]["timestamp"])-time,
         clean=dict(raw_path=r["raw_path"],sensor_root=r["sensor_root"],frame_index=near,token=clean[3]["token"]),moved=dict(raw_path=str(src),sensor_root=str(folder),frame_index=3,token=derived[3]["token"]),
         front_sha=[clean_photo,other],parent_index=int(parent),initial_states=[a,b])
def plan():
    meta=read(SRC/"complete.json");tokens=np.load(SRC/"token.npy").astype(str);who={}
    session=np.load(T/"runtime/corpus-raw/TRAIN/session.npy",mmap_mode="r").astype(str)
    for role in QUOTA:
        ids=np.load(SRC/(role+"-rows.npy"));who.update({tokens[i]:(role,session[i]) for i in ids})
    if len(who)!=len(tokens):raise ValueError("Source identity mapping incomplete")
    file=next((SOURCE/"manifests"/SUB).glob("*_hist.json"));children={x for group in read(file).values() for x in group}
    by={}
    for child in children:
        par=child.split("-")[0]
        if par in who and (par not in by or key(child)<key(by[par])):by[par]=child
    plans=read(TRAIN/"plan.json");raw={}
    for it in plans["chunks"]:
        p=TRAIN/(it["name"]+".json")
        if sha(p)!=it["sha256"]:raise ValueError("Source G2 task plan changed")
        for row in read(p):
            if row["token"] in by:raw[row["token"]]=row
    if set(raw)!=set(by):raise ValueError("Lost source parent")
    for role,count in QUOTA.items():
        groups={}
        for parent in by:
            r,g=who[parent]
            if r==role:groups.setdefault(g,[]).append(parent)
        for g,l in groups.items():l.sort(key=key)
        gnames=sorted(groups,key=key)
        order=[v for k in range(max(len(g) for g in groups.values())) for name in gnames for v in groups[name][k:k+1]]
        accepted={};checked=0
        while len(accepted)<count and checked<len(order):
            extra=max(200,round(1.35*(count-len(accepted))))
            chunk=order[checked:checked+extra];checked+=len(chunk)
            tasks={}
            for parent in chunk:
                row=raw[parent]
                tasks.setdefault(row["raw_path"],[]).append((role,who[parent][1],row,by[parent]))
            def verify_group(item):
                name,group=item
                with Path(name).open("rb") as source:data=pickle.load(source)
                return [identify(w,data) for w in group]
            with ThreadPoolExecutor(4) as pool:
                for group in pool.map(verify_group,sorted(tasks.items())):
                    for pair in group:
                        if pair is not None:accepted[pair["parent"]]=pair
        selected=[accepted[x] for x in order if x in accepted][:count]
        if len(selected)!=count or len({p['parent'] for p in selected})!=count:raise ValueError(f"Incomplete source pair coverage {role}: {len(selected)}/{count}")
        selected.sort(key=lambda r:(r["clean"]["raw_path"],r["at_us"]))
        out=OUT/"rosters"/(role+".json");write(out,selected)
        write(out.with_name(role+"-accepted.json"),dict(rows=count,raw_pairs_checked=checked,parent_manifest=sha(file),source=sha(SRC/"complete.json"),roster=sha(out),
          registered=sha(REG),recordings=len({x["recording"] for x in selected}),median_offset_m=float(np.median([x["offset_m"] for x in selected])),
          max_abs_clock_delta_us=max(abs(v["clock_delta_us"]) for v in selected)))
        print(role,count,checked,flush=True)
    groups=[{r["recording"] for r in read(OUT/"rosters"/(role+".json"))} for role in QUOTA]
    if any(groups[i]&groups[j] for i in range(3) for j in range(i)):raise ValueError("Training and evaluation source recordings overlap")
    write(OUT/"rosters/complete.json",dict(registered=sha(REG),roles={r:sha(OUT/"rosters"/(r+"-accepted.json")) for r in QUOTA}))
if __name__=="__main__":plan()
