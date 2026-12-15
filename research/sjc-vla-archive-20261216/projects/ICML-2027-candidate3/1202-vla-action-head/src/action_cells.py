"""Build budgeted command partitions from observations of ego motion alone."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from tracking_geometry import COARSE_STEPS, TrackingLookup, load_vocabulary


SPEEDS = np.array([0., 1., 2., 4., 6., 8., 10., 13., 17., 23., 32.], np.float32)


def signature(poses):
    # Relative to an oriented vehicle, lateral offsets separate footprints
    # faster than the same longitudinal offset. Include heading on the circle.
    x, y, yaw = poses.transpose(2,0,1)
    return np.stack([x/4.8,y/2.0,np.sin(yaw),np.cos(yaw)],axis=-1).reshape(len(x),-1).astype(np.float32)


def partition(poses, count, seed):
    x = signature(poses)
    model = MiniBatchKMeans(n_clusters=count, random_state=seed, batch_size=1024,
                            n_init=1,max_iter=60,max_no_improvement=10,reassignment_ratio=0.)
    assignments = model.fit_predict(x)
    # Retain potentially empty cells: they have no candidate at deployment.
    return assignments.astype(np.int32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracker",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cells",type=int,default=256)
    args=p.parse_args()
    start=time.monotonic()
    tracker=TrackingLookup(args.tracker)
    vocab=load_vocabulary()
    nom=partition(vocab[:,COARSE_STEPS],args.cells,1202)
    ids=np.arange(len(vocab))
    tracked=[]
    for vx in SPEEDS:
        xy=tracker.query(float(vx),0.,ids,steps=COARSE_STEPS)
        tracked.append(partition(xy,args.cells,1202))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez(args.out,nominal=nom,tracked=np.stack(tracked),speeds=SPEEDS,
             cells=np.array(args.cells),vocabulary_sha256=json.loads((args.tracker/"TABLE.json").read_text())["vocabulary_sha256"])
    print(json.dumps({"cell_budget":args.cells,"unique":[int(len(np.unique(x))) for x in [nom,*tracked]],
                      "elapsed_s":time.monotonic()-start}),flush=True)


if __name__=="__main__":
    main()
