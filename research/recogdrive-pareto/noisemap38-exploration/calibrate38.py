"""Train-fold-only calibration for one fixed displacement-dose experiment."""
import os
import sys
from pathlib import Path
import numpy as np

def root():
    return Path(os.environ["OUT38"])

def load(model, row):
    from recover37 import path
    with np.load(path(model,row), allow_pickle=False) as f:
        return {k:f[k] for k in f.files if k != "child_chain"}

def calibrate(model):
    from panel36 import read
    from engine34 import put, save_array
    from export37 import geometry
    from recover37 import KINDS, ARMS
    # Zero-intercept ridge per cause: execution projection = beta * nominal gain.
    # Pool both ranks, never rep. Do not tune on PDMS or retry outcomes.
    xy = np.zeros((len(KINDS),4))
    for row in read()["cal_rows"]:
        f = load(model, row)
        if not len(f["picks"]):
            continue
        idx = {int(k):i for i,k in enumerate(f["picks"])}
        for j in np.flatnonzero(f["arm"] == ARMS.index("P")):
            k = int(f["slot"][j])
            i = idx[k]
            g = f["gain"][i]
            moved = geometry(f, i, j, k)["track_proj"]
            xy[KINDS.index(str(f["kind"][i]))] += [1,g*g,g*moved,moved*moved]
    beta = np.clip((xy[:,2]+.05)/(xy[:,1]+.05),0.,2.)
    put(root()/f"public/fit/{model}.json.gz", dict(model=model, kinds=KINDS,
        schema="r38-dose-v1", fit_part="cal", columns=["n","xx","xy","yy"],
        sums=xy.tolist(), beta=beta.tolist()))
    save_array(root()/"private"/("fit-"+model+".npz"), beta=beta)

def dose(kind, gain, beta, part):
    from recover37 import KINDS
    b = np.ones(len(kind)) if part=="cal" else np.array([beta[KINDS.index(x)] for x in kind])
    return np.clip(.10/np.maximum(b*gain,1.e-8),.25,3.)

if __name__=="__main__":
    calibrate(sys.argv[1])
