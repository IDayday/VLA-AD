"""Review apparent oscillations using the sign sequence and road-coordinate errors."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import pickle
import numpy as np
import pandas as pd
from source_data import ROOT, SIM_ROOT, global_planar, local_poses, retry, load_candidates, write


def alternating(record):
    row,signature,speed=record
    _,part,child,file,_,_=row
    binary=retry((SIM_ROOT/"navsim_logs"/part/file).read_bytes)
    if sha256(binary).hexdigest()!=signature:
        raise ValueError(child)
    frames=pickle.loads(binary)
    track=np.array([global_planar(f) for f in frames])
    p=local_poses(track,track[3])
    delta=np.rad2deg(np.diff(np.unwrap(p[3:,2])))
    signs=np.sign(delta[abs(delta)>=.5])
    flips=int(np.sum(signs[1:]!=signs[:-1]))
    return dict(child=child,flips=flips,delta=delta.round(3).tolist())


def main():
    features=pd.read_pickle(ROOT/"work/derived.pkl")
    rows=load_candidates()
    # A return maneuver may turn once to rejoin the route and once to align.
    # Require stronger clearance, score and convergence than the default recovery gate.
    subset=features[(features.failed_flags=="oscillation") & features.corrected &
                    (features.score>=.95) & (features.quality>.89) & (features.swing<23) &
                    (features.lat4.abs()<=.7) & (features.yaw4.abs()<=6) &
                    (features.margin4>.2) & (features.lat3.abs()<=.8) &
                    (features.lat2.abs()<features.lat0.abs()+.3) &
                    (features.jump<3)]
    inputs=[[rows[i],features.source_sha.at[i],float(features.speed.at[i])] for i in subset.index]
    with ThreadPoolExecutor(8) as pool:
        checks=list(pool.map(alternating,inputs))
    accepted=[row for check,row in zip(checks,inputs,strict=True) if check["flips"]==1]
    write(ROOT/"records/single-correction.json",checks)
    write(ROOT/"data/single-correction-views.json",accepted)
    print(len(features),len(subset),len(accepted),sum(r[2]>5 for r in accepted))


if __name__=="__main__":
    main()
