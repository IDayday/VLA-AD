"""Measure global start displacement between perturbations of a common parent."""
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from hashlib import sha256
import pickle

from source_data import ROOT, SIM_ROOT, global_planar, load_candidates, retry, write


def state(row):
    _, part, child, filename, log, _=row
    raw=retry((SIM_ROOT/"navsim_logs"/part/filename).read_bytes)
    frames=pickle.loads(raw)
    f=frames[3]
    assert f["log_token"]==child
    pose=global_planar(f)
    previous=global_planar(frames[0])
    return [child,sha256(raw).hexdigest(),*map(float,pose[:2]),*map(float,previous[:2]),int(f["timestamp"])]


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    data=load_candidates()[args.shard::args.shards]
    if args.smoke:
        print(state(data[0]))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            result=list(pool.map(state,data,chunksize=128))
        write(ROOT/"work"/f"initial-{args.shard}.json",result)
        print(len(result))
