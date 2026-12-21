"""Private NAVSIM image cache. Only run --scan on trusted local pickle logs.

1. --scan --logs DIR --images DIR [--sides] reads history ending at each token.
2. --backend internvl --allow-local-code --model DIR --images DIR [--rank R --world W]
3. --verify binds all shards to the manifest. All stages require --manifest M --out V.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle

import numpy as np
import torch
from torch.nn import functional as F


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def publish(tmp, dst):
    # Single writer per shard. Never replace an earlier receipt.
    check(not dst.exists(), "use a fresh cache or remove the incomplete shard")
    tmp.rename(dst)


def write(path, doc):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(doc, sort_keys=True, allow_nan=False)+"\n")
    publish(tmp, path)


def manifest_rows(path):
    with np.load(path, allow_pickle=False) as d:
        rows, tokens = d["row"], d["token"]
    check(rows.ndim == 1 and rows.dtype.kind in "iu" and len(rows) and rows.min() >= 0
          and len(np.unique(rows)) == len(rows) and tokens.shape == rows.shape
          and tokens.dtype.kind in "US", "row/token layout")
    tokens = tokens.astype(str)
    check(len(np.unique(tokens)) == len(rows) and (tokens != "").all(), "duplicate/empty token")
    ix = rows.argsort()
    return rows[ix], tokens[ix]


def absolute(frame):
    # Match Quaternion(*wxyz).yaw_pitch_roll[0] in navsim/common/dataclasses.py.
    q = np.array(frame["ego2global_rotation"], dtype=float)
    n = np.linalg.norm(q)
    check(q.shape == (4,) and abs(n-1) < .01, "bad quaternion")
    w,x,y,z = q/n
    return (*frame["ego2global_translation"][:2], np.arctan2(2*(w*z-x*y), 1-2*(y*y+z*z)))


def history(frames, idx, sides, units):
    check(idx >= 3, "missing history at "+str(frames[idx]["token"]))
    seq = frames[idx-3:idx+1]
    check(len({f["log_name"] for f in seq}) == 1 and len({f["token"] for f in seq}) == 4,
          "duplicate token or cross-log history")
    times = np.asarray([f["timestamp"] for f in seq], dtype=np.float64)
    dt = (times-times[-1])/units
    check(((np.diff(dt) > .25) & (np.diff(dt) < .75)).all(), "expect ordered 2 Hz NAVSIM history")
    x,y,h = np.asarray([absolute(f) for f in seq]).T
    x,y = x-x[-1], y-y[-1]
    c,s = np.cos(h[-1]),np.sin(h[-1])
    pose = np.stack([c*x+s*y, -s*x+c*y, (h-h[-1]+np.pi)%(2*np.pi)-np.pi, dt],-1)
    check(np.isfinite(pose).all(), "nonfinite pose")
    paths = [f["cams"]["CAM_F0"]["data_path"] for f in seq]
    if sides:
        paths.extend(seq[-1]["cams"][k]["data_path"] for k in ("CAM_L0","CAM_R0"))
        pose = np.concatenate([pose, np.zeros((2,4))])
    check(len(set(paths)) == len(paths), "duplicated observation")
    return paths, pose


def scan(a):
    rows,tokens = manifest_rows(a.manifest)
    wanted = {t:i for i,t in enumerate(tokens)}
    poses = np.empty((len(rows), 6 if a.sides else 4, 4), np.float32)
    slots = np.full(poses.shape[:2], -1, np.int64)
    paths = {}
    root = a.images.resolve()
    for log in sorted(a.logs.glob("*.pkl")):
        with log.open("rb") as f:
            frames = pickle.load(f)  # trusted private NAVSIM archives only
        for idx, frame in enumerate(frames):
            i = wanted.get(frame["token"])
            if i is None:
                continue
            check(slots[i,0] < 0, "ambiguous log token")
            names,poses[i] = history(frames,idx,a.sides,a.units)
            for j,name in enumerate(names):
                rel = str((root/name).resolve().relative_to(root))
                if rel not in paths:
                    check((root/rel).is_file(), "missing input "+rel)
                    paths[rel] = len(paths)
                slots[i,j] = paths[rel]
    check((slots >= 0).all(), f"missing {int((slots[:,0] < 0).sum())} tokens in logs")
    tmp = a.out/"scan.partial"
    with tmp.open("wb") as f:
        np.savez(f, row=rows,token=tokens,pose=poses,slots=slots,
                 paths=np.asarray(list(paths)),image_root=str(root))
    publish(tmp,a.out/"index.npz")
    print({"rows":len(rows),"unique_images":len(paths),"views":slots.shape[1]})


def index(folder, manifest):
    path = folder/"index.npz"
    rows, tokens = manifest_rows(manifest)
    with np.load(path,allow_pickle=False) as d:
        np.testing.assert_array_equal(rows,d["row"])
        np.testing.assert_array_equal(tokens,d["token"])
        pose,slots,paths = d["pose"],d["slots"],d["paths"]
        image_root = d["image_root"].item()
    check(slots.shape in ((len(rows),4),(len(rows),6)) and pose.shape == slots.shape+(4,)
          and (pose[:,:3,3] < 0).all() and (pose[:,3:] == 0).all()
          and len(set(paths))==len(paths) and np.array_equal(np.unique(slots),np.arange(len(paths))),
          "invalid history index")
    return rows,pose,slots,paths,image_root,sha(path)


def load_vision(a):
    check(a.model.exists(), "local model required")
    if a.backend == "jit":
        # A trusted wrapper returning spatial B,C,H,W patch features.
        model = torch.jit.load(str(a.model),map_location="cpu").eval()
        return model,sha(a.model)
    from transformers import AutoModel
    if a.backend == "internvl":
        check(a.allow_local_code, "review local InternVL code and pass --allow-local-code")
        parent = AutoModel.from_pretrained(str(a.model), local_files_only=True, trust_remote_code=True,
                    use_flash_attn=False, low_cpu_mem_usage=True, torch_dtype=torch.bfloat16)
        model = parent.vision_model
    else:
        model = AutoModel.from_pretrained(str(a.model),local_files_only=True,trust_remote_code=False)
        check(model.config.model_type in ("dinov2","dinov2_with_registers"), "unsupported DINO config")
    h = hashlib.sha256(model.config.to_json_string().encode())
    for name,val in model.state_dict().items():
        h.update(name.encode())
        h.update(val.contiguous().reshape(-1).view(torch.uint8).numpy())
    return model.eval(), h.hexdigest()


def encode(model,x,backend):
    if backend == "jit":
        z = model(x)
    else:
        y = model(pixel_values=x, return_dict=True).last_hidden_state
        patch = model.config.patch_size
        check(x.size(2)%patch == x.size(3)%patch == 0, "image dimensions must align to patch size")
        h,w = x.size(2)//patch,x.size(3)//patch
        start = 1+int(getattr(model.config,"num_register_tokens",0))
        check(y.ndim == 3 and y.size(1) == start+h*w, "unknown CLS/register convention")
        z = y[:,start:].transpose(1,2).reshape(len(x),-1,h,w)
    check(z.ndim == 4 and len(z) == len(x) and z.size(2)>=6 and z.size(3)>=10, "need spatial BCHW")
    return F.adaptive_avg_pool2d(z.float(),(6,10)).permute(0,2,3,1).cpu().half().numpy()


@torch.inference_mode()
def extract(a):
    from PIL import Image
    _,_,_,paths,root,digest = index(a.out,a.manifest)
    check(str(a.images.resolve())==root, "image root mismatch")
    check(0<=a.rank<a.world<=len(paths) and a.batch>0,"sharding")
    lo,hi = [len(paths)*r//a.world for r in (a.rank,a.rank+1)]
    path = a.out/f"grid-{a.rank}.npy"
    tmp = path.with_suffix(".partial")
    check(not path.exists() and not (a.out/"COMPLETE.json").exists(),"existing shard")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type=="cuda" and a.backend!="jit" else torch.float32
    net,model_sha = load_vision(a)
    net.to(device=device,dtype=dtype)
    if a.square:
        check(a.backend != "jit", "specify a dynamic 252x420 JIT encoder")
        h = w = int(net.config.image_size)
    else:
        h,w = 252,420
    mean = np.array([.485,.456,.406],np.float32)
    std = np.array([.229,.224,.225],np.float32)
    for start in range(lo,hi,a.batch):
        arr = []
        for name in paths[start:min(hi,start+a.batch)]:
            with Image.open(a.images/name) as im:
                rgb = im.convert("RGB").resize((w,h),Image.Resampling.BICUBIC)
                arr.append((np.asarray(rgb,np.float32)/255-mean)/std)
        x = torch.from_numpy(np.stack(arr)).permute(0,3,1,2).to(device=device,dtype=dtype)
        z = encode(net,x,a.backend)
        check(np.isfinite(z).all(),"bad patches")
        if start == lo:
            grid = np.lib.format.open_memmap(tmp,"w+",np.float16,(hi-lo,*z.shape[1:]))
        grid[start-lo:start-lo+len(z)] = z
    grid.flush()
    channels = grid.shape[-1]
    del grid
    publish(tmp,path)
    receipt = dict(rank=a.rank,world=a.world,lo=lo,hi=hi,channels=channels,backend=a.backend,
                   model=model_sha,index=digest,dtype=str(dtype),format=f"imagenet-rgb-resize-{h}x{w}-grid6x10-v1",
                   sha256=sha(path))
    write(path.with_suffix(".json"),receipt)
    print(receipt)


def signature(doc):
    return hashlib.sha256(json.dumps(doc,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def verify(a):
    rows,_,slots,paths,_,digest = index(a.out,a.manifest)
    docs = [json.loads(p.read_text()) for p in a.out.glob("grid-*.json")]
    docs.sort(key=lambda d:d["rank"])
    check(docs and len(docs)==docs[0]["world"],"missing shard")
    world = len(docs)
    for i,d in enumerate(docs):
        path = a.out/f"grid-{i}.npy"
        check(d["rank"]==i and d["index"]==digest and d["lo"]==len(paths)*i//world
              and d["hi"]==len(paths)*(i+1)//world,"shard range")
        for k in ("backend","model","dtype","format","channels","world"):
            check(d[k]==docs[0][k],"inconsistent shard "+k)
        x = np.load(path,mmap_mode="r",allow_pickle=False)
        check(x.shape==(d["hi"]-d["lo"],6,10,d["channels"]) and x.dtype==np.float16
              and sha(path)==d["sha256"],"corrupt image shard")
    saved = dict(shards=docs,rows=len(rows),views=slots.shape[1],index=digest)
    dst = a.out/"COMPLETE.json"
    if dst.exists():
        check(saved==json.loads(dst.read_text()),"changed cache")
    else:
        write(dst,saved)
    print({"identity":signature(saved),"channels":docs[0]["channels"],"views":slots.shape[1]})


class VisualCache:
    """Call --verify before training. No pickle, GT, privileged states or future frames at readout."""
    def __init__(self,folder,manifest):
        self.folder = Path(folder)
        rows,self.pose,self.slots,paths,_,digest = index(self.folder,manifest)
        self.lookup = {int(r):i for i,r in enumerate(rows)}
        saved = json.loads((self.folder/"COMPLETE.json").read_bytes())
        self.identity = signature(saved)
        check(saved["index"] == digest and len(rows)==saved["rows"]
              and self.slots.shape[1]==saved["views"],"index mismatch")
        self.channels = saved["shards"][0]["channels"]
        self.views = saved["views"]
        self.starts = np.asarray([d["lo"] for d in saved["shards"]])
        self.maps = None

    def __getstate__(self):
        return dict(vars(self),maps=None)

    def __getitem__(self,row):
        if self.maps is None:
            self.maps = [np.load(self.folder/f"grid-{i}.npy",allow_pickle=False,mmap_mode="r")
                         for i in range(len(self.starts))]
        i = self.lookup[int(row)]
        slots = self.slots[i]
        pieces = np.searchsorted(self.starts,slots,side="right")-1
        return np.stack([self.maps[k][s-self.starts[k]] for s,k in zip(slots,pieces)]),self.pose[i].copy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--manifest",required=True,type=Path)
    for opt in ("images","logs","model"):
        parser.add_argument("--"+opt,type=Path)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--scan",action="store_true")
    stages.add_argument("--verify",action="store_true")
    parser.add_argument("--sides",action="store_true")
    parser.add_argument("--square",action="store_true",help="resize to native square for fixed-shape towers")
    parser.add_argument("--allow-local-code",action="store_true")
    parser.add_argument("--backend",choices=["dinov2","internvl","jit"],default="internvl")
    parser.add_argument("--units",type=float,default=1e6,help="timestamp units per second")
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--world",type=int,default=1)
    parser.add_argument("--rank",type=int,default=0)
    a = parser.parse_args(argv)
    a.out.mkdir(exist_ok=True,parents=True)
    if a.verify:
        verify(a)
    elif a.scan:
        check(a.logs and a.images and a.units>0, "scan needs --logs and --images")
        scan(a)
    else:
        check(a.images and a.model and not a.sides, "extraction needs --images --model, --sides is scan only")
        os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
        extract(a)


if __name__ == "__main__":
    main()
