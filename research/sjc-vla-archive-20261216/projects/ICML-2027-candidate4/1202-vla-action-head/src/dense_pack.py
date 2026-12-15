"""Pack all 8,192 TRAIN probe utilities in the exact order of the raw VLM feature corpus."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import numpy as np
from score_pack import PackedDriveSuprim, digest
from train_data import embedding

def pack(output, limit, workers):
    corpus = Path("runtime/corpus-raw/TRAIN")
    source = PackedDriveSuprim("results/drivesuprim-pack")
    v1path = Path("results/dawam-v1-pack/TRAIN.npy")
    logged = np.load(v1path, mmap_mode="r")
    token = np.load(corpus/"token.npy",mmap_mode="r")[:limit]
    rows = np.load(corpus/"label_row.npy",mmap_mode="r")[:limit]
    if len(set(rows.tolist()))!=len(rows) or not np.array_equal(source.tokens[rows],token):
        raise ValueError("The probe-label rows must match the raw TRAIN token sequence")
    output.mkdir(parents=True,exist_ok=False)
    n,k=len(rows),len(source.poses_2hz)
    create=lambda name,dtype:np.lib.format.open_memmap(output/(name+".npy"),mode="w+",dtype=dtype,shape=(n,k))
    reward=create("reward",np.float32)
    order=create("order",np.uint16)
    gt=np.load(corpus/"gt.npy",mmap_mode="r")[:limit]
    basis=embedding(source.poses_2hz).astype(np.float64)/math.sqrt(8)
    base=np.sum(basis*basis,axis=1)
    coeff=np.array([0.,.015,.045,.12,.35],dtype=np.float64)
    teachers=np.empty((n,len(coeff)),dtype=np.uint16)
    blocks=rows//source.block_size
    def calc(block):
        subset=np.flatnonzero(blocks==block)
        mask=rows[subset]%source.block_size
        components=source._block("TRAIN",int(block))[mask].astype(np.float32)
        nc,dac,ttc,ep,ddc,lk,tlc,hc=np.moveaxis(components,-1,0)
        q=.5*logged[rows[subset],:,5].astype(np.float32)+.5*(nc*dac*ddc*tlc*(5*ep+5*ttc+2*lk+2*hc)/14)
        if not np.isfinite(q).all() or q.min()<0 or q.max()>1:
            raise ValueError("Unexpected TRAIN utility")
        reward[subset]=q
        order[subset]=np.argsort(q,axis=1,kind="stable").astype(np.uint16)
        coords=embedding(gt[subset]).astype(np.float64)/math.sqrt(8)
        dist=np.sqrt(np.maximum(0,(coords*coords).sum(1)[:,None]+base[None]-2*coords@basis.T))
        for j,reg in enumerate(coeff):
            # Among equally scored commands the one closest to the logged expert breaks the tie.
            values=q-reg*dist
            tops=values==values.max(axis=1,keepdims=True)
            teachers[subset,j]=np.where(tops,dist,np.inf).argmin(axis=1)
        return len(subset)
    with ThreadPoolExecutor(workers) as pool:
        completed=sum(pool.map(calc,np.unique(blocks)))
    if completed!=n:raise ValueError("Missing TRAIN rows")
    reward.flush();order.flush()
    for key,values in {"token":token,"poses":source.poses_2hz,"teachers":teachers,"coefficient":coeff}.items():
        np.save(output/(key+".npy"),values,allow_pickle=False)
    paths=sorted(output.glob("*.npy"))
    source_paths=[corpus/"complete.json",corpus/"label_row.npy",Path("results/dawam-v1-pack/complete.json"),Path("results/drivesuprim-pack/complete.json")]
    receipt=dict(scope="TRAIN",rows=n,actions=k,raw_token_sha256=digest(corpus/"token.npy"),
                 full=n==source.split_rows["TRAIN"],weight_v1=.5,weight_v2_proxy=.5,
                 coefficient=coeff.tolist(),file_sha256={p.name:digest(p) for p in paths},
                 source_sha256={str(p):digest(p) for p in source_paths},
                 formula="(DA-WAM v1 score + nc*dac*ddc*tlc*(5*ep+5*ttc+2*lk+2*hc)/14)/2")
    (output/"complete.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(n,k,"TRAIN rows packed",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--limit",type=int);p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();pack(a.output,a.limit,a.workers)
