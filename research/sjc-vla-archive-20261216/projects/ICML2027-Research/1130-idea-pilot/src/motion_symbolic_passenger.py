"""Same ordinary passenger car in both counterexamples; only upstream distance moves."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import math

import numpy as np

from motion_symbolic import MIN_MARGIN, OUT, load, projection_rows, read, roster, write
from motion_symbolic_audit import Corner

LENGTH,WIDTH=4.5,1.8


def evaluate(row):
    data,_,actions=load(row["panel"])
    r=read(OUT/"full"/(row["id"]+".json"))
    i=row["idx"]
    paths,speeds=data["paths"][i],data["speeds"][i]
    output=[]
    @lru_cache(maxsize=None)
    def rows(w,a):
        p=projection_rows(paths[a],speeds[w])
        return p[...,0],p[...,1]*LENGTH+p[...,2]*WIDTH+p[...,3]
    @lru_cache(maxsize=None)
    def corner(w,a):
        return Corner(paths[a],float(speeds[w]))
    for cell in r["cells"]:
        w,a=cell["w"],cell["a"]
        if a>=7 or cell["status"]!="opposed_witnesses":
            continue
        problems=[(ww,aa) for ww in range(2) for aa in range(2)]+[(w,a)]
        pair={}
        # These split points include all changes in the +/- tolerance predicates.
        for limit in (.100000001,4e-9):
            gap=[0.,100.]
            for ww,aa in problems:
                slope,intercept=rows(ww,aa)
                for sign in (-1,1):
                    z=(sign*limit-intercept[slope!=0])/slope[slope!=0]
                    gap.extend(z[(z>=0)&(z<=100)].tolist())
            cuts=np.unique(gap)
            points=np.unique(np.r_[cuts,(cuts[:-1]+cuts[1:])/2])
            margins=[]
            for ww,aa in problems:
                slope,intercept=rows(ww,aa)
                margins.append((slope[...,None]*points+intercept[...,None]).max(axis=1).min(axis=0))
            observed=np.min(np.array(margins[:4])*(-data["probes"][i].reshape(-1,1)),axis=0)
            for label in (-1,1):
                if label in pair:
                    continue
                slack=np.minimum(observed,-margins[-1]*label)
                j=int(np.argmax(slack))
                if slack[j] < limit-1e-13:
                    continue
                geom=[float(points[j]),LENGTH,WIDTH]
                traces=[corner(ww,aa).margins(geom) for ww,aa in problems]
                physical=[float(min(t)) for t in traces]
                strict=min(m*(-sgn) for m,sgn in zip(physical,[*data["probes"][i].ravel(),label]))
                if strict > (.1 if limit>.1 else MIN_MARGIN):
                    pair[label]=dict(target=label,g_L_W_m=geom,physical_margins_m=physical,
                                     strictness_m=strict,target_trace_m=[float(m) for m in traces[-1]])
            if len(pair)==2: break
        output.append(dict(w=w,a=a,name=actions[a],both=len(pair)==2,
                           both_point1=bool(len(pair)==2 and min(x["strictness_m"] for x in pair.values())>=.1),
                           witnesses=pair))
    result=dict(id=row["id"],panel=row["panel"],cells=output)
    write(OUT/"passenger"/(row["id"]+".json"),result)
    return result


def main():
    rows=roster()
    (OUT/"passenger").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        all_results=list(pool.map(evaluate,rows))
    counts=Counter()
    chosen=None
    for row,result in zip(rows,all_results):
        for c in result["cells"]:
            for group in ("all",row["panel"]):
                counts[group+"_total"]+=1
                counts[group+"_both"]+=int(c["both"])
                counts[group+"_both_point1"]+=int(c["both_point1"])
            if row["pilot"] and c["both_point1"] and chosen is None:
                chosen=(row,c)
    write(OUT/"passenger-counts.json",dict(counts))
    if chosen is None:
        raise ValueError("No equal-body pair in the pilot meets the 0.1m display rule")
    row,c=chosen
    i=row["idx"]; data,_,names=load(row["panel"])
    speeds=data["speeds"][i]; w,a=c["w"],c["a"]; path=data["paths"][i,a]
    example=dict(case_id=row["id"],panel=row["panel"],group=row["group"],input_hash=row["sha256"],
          selection="First pilot state hash/world/action with 0.10 m on both sides of all five label thresholds; fixed L=4.5 and W=1.8.",
          speeds_m_s=speeds.tolist(),world=w,action=names[a],source_actions=names[:2],
          probe_contact=data["probes"][i].tolist(),minus_one="pass",one="contact",
          frame="lane-aligned x, actor center (g+vt,0), ego 3.0m x 1.6m",target_path_xyyaw=path.tolist(),paired=[])
    for ex in c["witnesses"].values():
        t=next((k for k,m in enumerate(ex["target_trace_m"]) if m<=0),int(np.argmin(ex["target_trace_m"])))
        x,y,yaw=path[t]; C,S=math.cos(yaw),math.sin(yaw); g,l,wi=ex["g_L_W_m"]; cx=g+speeds[w]*t/4
        vertices=[(-1,-1),(1,-1),(1,1),(-1,1)]
        example["paired"].append(dict(target=ex["target"],g_L_W_m=ex["g_L_W_m"],probe_margins_m=ex["physical_margins_m"][:4],
                  target_min_margin_m=min(ex["target_trace_m"]),frame_index=t,t_seconds=t/4,frame_margin_m=ex["target_trace_m"][t],
                  target_trace_m=ex["target_trace_m"],frame_choice="first contact" if ex["target"]==1 else "smallest clearance",
                  ego_center_xyyaw=[x,y,yaw],actor_center_xyyaw=[cx,0,0],
                  ego_corners_xy=[[x+i*1.5*C-j*.8*S,y+i*1.5*S+j*.8*C] for i,j in vertices],
                  actor_corners_xy=[[cx+i*l/2,j*wi/2] for i,j in vertices]))
    write(OUT/"example-passenger.json",example)
    print(dict(counts),row["id"],c["name"],flush=True)


if __name__=="__main__":
    main()
