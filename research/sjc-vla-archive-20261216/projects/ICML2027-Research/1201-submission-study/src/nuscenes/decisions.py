"""Motion differences and zero-query driving heuristics for every native candidate."""

import argparse

import numpy as np

from data import INPUT, OUTPUT, can, read, save, sha


def progress(case, local):
    path=np.asarray(can(case["scene"],"route"))
    window=np.diff(path,axis=0)
    dist=np.linalg.norm(window,axis=1)
    keep=dist>1e-6
    starts,lengths=path[:-1][keep],dist[keep]
    direction=window[keep]/lengths[:,None]
    prefix=np.r_[0.,np.cumsum(lengths)[:-1]]
    gx,gy,yaw=case["ego"]["absolute_rear_axle"]
    origin=np.array([gx,gy])
    projection=np.clip(np.sum((origin-starts)*direction,axis=1),0,lengths)
    distances=np.linalg.norm(starts+projection[:,None]*direction-origin,axis=1)
    angular=np.abs(np.angle(np.exp(1j*(np.arctan2(direction[:,1],direction[:,0])-yaw))))
    nearest=np.argmin(np.where((angular<np.pi/3)&(distances<5),distances+.15*angular,np.inf))
    if not ((distances[nearest]<5) and (angular[nearest]<np.pi/3)):
        raise ValueError("Initial pose lacks a valid current-route projection")
    initial=prefix[nearest]+projection[nearest]
    c,s=np.cos(yaw),np.sin(yaw)
    dest=local@np.array([[c,s],[-s,c]])+origin
    low=np.maximum(0.,initial-5-prefix)
    high=np.minimum(lengths,initial+80-prefix)
    result=[]
    for point in dest:
        along=np.clip(np.sum((point-starts)*direction,axis=1),low,high)
        gap=np.linalg.norm(starts+along[:,None]*direction-point,axis=1)
        choice=np.argmin(np.where(low<=high,gap,np.inf))
        result.append(prefix[choice]+along[choice]-initial)
    return np.asarray(result)


def report(split):
    development=read(OUTPUT/"development-native-scores.json")["cases"]
    fixed=int(np.argmax((~np.array([r["collision"] for r in development])).sum(axis=0)))
    geometry=OUTPUT/(split+"-native-scores.json")
    score=read(geometry)["cases"]
    visuals={r["token"]:r for r in read(INPUT/(split+"-visual.json"))["cases"]}
    out=[]
    for row in score:
        raw=read(OUTPUT/(split+"-infer")/(row["token"]+".json"))
        xy=np.array([r["native_trajectory"] for r in raw["actions"]])[:,:40,:2]
        pass_mask=~np.array(row["collision"])
        pairwise=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
        medoid=int(np.argmin(pairwise.mean(axis=(1,2))))
        lengths=np.linalg.norm(np.diff(xy,axis=1,prepend=np.zeros((len(xy),1,2))),axis=-1).sum(axis=1)
        route=progress(visuals[row["token"]],xy[:,-1])
        idx={"first":0,"development_fixed":fixed,"geometric_consensus":medoid,
             "max_route_progress":int(np.argmax(route)),"max_path_length":int(np.argmax(lengths)),
             "fallback_if_first_hits":int(np.flatnonzero(pass_mask)[0]) if pass_mask.any() else 0}
        out.append({"token":row["token"],"scene":row["scene"],"ids":row["ids"],
              "unique_native_xy_4s":len({p.tobytes() for p in xy}),"pass_count":int(pass_mask.sum()),
              "max_endpoint_difference_m":float(pairwise[:,:,-1].max()),
              "max_mean_waypoint_difference_m":float(pairwise.mean(axis=2).max()),
              "route_progress_m":route.tolist(),"path_lengths_m":lengths.tolist(),
              "collision":row["collision"],"strategy_index":idx,
              "strategy_pass":{k:bool(pass_mask[i]) for k,i in idx.items()}})
    return {"split":split,"scores_sha256":sha(geometry),"fixed_slot":fixed,"cases":out,
        "per_strategy_pass":{k:sum(r["strategy_pass"][k] for r in out) for k in out[0]["strategy_pass"]},
        "native_slot_pass_counts":(~np.array([r["collision"] for r in out])).sum(axis=0).tolist(),
        "denominator":len(out),"mixed_cases":sum(0<r["pass_count"]<len(r["ids"]) for r in out),
        "first_rescuable":sum(r["collision"][0] and r["pass_count"]>0 for r in out)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=("development","confirmation"),default="development")
    split=p.parse_args().split
    result=report(split)
    save(OUTPUT/(split+"-decisions.json"),result)
    print(result["per_strategy_pass"])
