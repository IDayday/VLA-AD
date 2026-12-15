"""Measure physically distinct plans reachable by the frozen policy after genuine alternative starts."""
from itertools import combinations
from pathlib import Path

import numpy as np

from dec04_interrupted_memory import DEST, chains
from pack_labels import atomic_json
from residual_panel import ROOT, read, sha
from tracking_geometry import load_vocabulary


EVIDENCE=ROOT/"evidence/resume-1204"
OUT=EVIDENCE/"reachable-starts"
REG=ROOT/"notes/reachable-starts-dec04.md"


def own(scope, strength):
    folder=DEST/scope
    if sha(folder/"support.npz")!=read(folder/"support.json")["support_sha256"]:
        raise ValueError("Unverified VLA transition graph")
    with np.load(folder/"support.npz") as a:
        tok,edge,base,trans,ids=(a[k] for k in ("token","edges","base_slot","t"+strength,"ids"))
    path=ROOT/"runs/metric-first-history-v1"/scope/(("online-constrained" if strength=="01" else "online-metric-first")+".npz")
    with np.load(path) as a:
        committed=dict(zip(a["token"],a["action_id"],strict=True))
    target=np.array([np.flatnonzero(row==committed[t]).item() for t,row in zip(tok,ids,strict=True)])
    vocab=load_vocabulary()
    def plans(i,slots):return vocab[ids[i,slots]]
    return tok, edge, base, trans, target, plans, {}, {"frozen_support":sha(folder/"support.npz"),"online":sha(path)}


def public():
    folder=ROOT/"cache/world4scorer-public/full"
    check=read(EVIDENCE/"native-audit/world4scorer-mechanism-verified.json")
    comp=folder/"mechanism/audited-chains.npz";routing=folder/"predictions/routing.npz"
    if sha(comp)!=check["mechanism_sources"][str(comp.relative_to(ROOT))]:
        raise ValueError("Changed audited tracker contract")
    opened=read(EVIDENCE/"native-audit/world4scorer-opened/opened-v2.2.json")
    if sha(routing)!=opened["coverage"]["routing_sha256"]:raise ValueError("Changed public online routing")
    with np.load(routing) as a:
        tok=a["token"];names=a["names"].tolist()
        base=a["action_id"][:,names.index("base")];target=a["action_id"][:,names.index("online")]
    ix={t:i for i,t in enumerate(tok)}
    graph=DEST/"TEST/support.npz"
    if read(DEST/"TEST/support.json")["support_sha256"]!=sha(graph):
        raise ValueError("Different official predecessor graph")
    with np.load(graph) as a:
        tokens=a["token"];edge=np.array([(ix[tokens[i]],ix[tokens[j]]) for i,j in a["edges"]],int)
    previous={int(j):(int(i),e) for e,(i,j) in enumerate(edge)}
    trans=np.full((len(edge),64),-1,np.int16);exact={}
    with np.load(comp) as a:
        for t,fs,matched in zip(a["token"],a["native_F"],a["certified_transition"],strict=True):
            j=ix[t];exact[j]=bool(matched)
            for f in fs[::-1]:
                j,e=previous[j]
                if trans[e,0]>=0:np.testing.assert_array_equal(trans[e],f)
                trans[e]=f
    archive=folder/"requests.npz"
    with np.load(archive) as a:
        np.testing.assert_array_equal(tok,a["token"])
        # Sealed model proposals at the anchor's current snapshot.
        xyz=a["proposals"][:,3].copy()
    def plans(i,slots):return xyz[i,slots]
    return tok,edge,base,trans,target,plans,exact,{"native_maps":sha(comp),"routing":sha(routing),"current_trajectories":sha(archive)}


def measure(inputs, public_planner):
    tok,edges,base,trans,online,plans,exact,sources=inputs
    stats={};detailed=[];depth_needed=[];reproduced=0
    def compare(commands,position):
        slots,origins=np.unique(commands,return_index=True)
        if len(slots)==1:return True,0.,0.,(int(origins[0]),int(origins[0]))
        trajectories=plans(position,slots).astype(float)
        pairs=[]
        for a,b in combinations(range(len(slots)),2):
            dif=trajectories[a]-trajectories[b]
            separation=float(np.linalg.norm(dif[:,:2],axis=1).max())
            yaw=float(np.max(np.abs(np.arctan2(np.sin(dif[:,2]),np.cos(dif[:,2])))))
            pairs.append((separation,yaw,int(origins[a]),int(origins[b])))
        maximum=max(pairs)
        equal=all(x[0]<=1e-6 and x[1]<=1e-6 for x in pairs)
        return equal,maximum[0],maximum[1],maximum[2:]
    for root,path in chains(len(tok),edges):
        if public_planner and len(path)<3:continue
        seq=np.asarray([root,*edges[path,1]],int)
        if len(path) and np.any(trans[path]<0):raise ValueError("Missing native map in an eligible trajectory")
        # Each row is a replay initiated at one real observation. The diagonal is the base.
        rollout=np.full((len(seq),len(seq)),-1,np.int16)
        for start in range(len(seq)):
            action=int(base[seq[start]]);rollout[start,start]=action
            for j in range(start+1,len(seq)):
                action=int(trans[path[j-1],action]);rollout[start,j]=action
        np.testing.assert_array_equal(rollout[0],online[seq]);reproduced+=len(seq)
        reachable={int(base[root])}
        for t,i in enumerate(seq):
            if t:reachable={int(base[i]),*(int(trans[path[t-1],v]) for v in reachable)}
            if reachable!=set(rollout[:t+1,t]):raise ValueError("Start enumeration disagrees with reachable-set propagation")
            if public_planner and t<3:continue
            first_depth=None
            for d in range(t+1):
                equal,*_=compare(rollout[:t-d+1,t],i)
                if equal:first_depth=d;break
            if first_depth is None:raise ValueError("A single realized start must yield a unique plan")
            depth_needed.append(first_depth)
            for d in (1,2,3):
                for extra in (0,1):
                    last=t-d-extra
                    if last<0:continue
                    ends=rollout[:last+1,t]
                    equal,mx,yaw,(a,b)=compare(ends,i)
                    statuses=["all"]
                    if public_planner:statuses.append("exact" if exact[i] else "discrepant")
                    for k in statuses:
                        value=stats.setdefault((d,extra,k),{"windows":0,"distinct_slot":0,"different_physical":0,"max_distances_m":[]})
                        value["windows"]+=1;value["distinct_slot"]+=int(len(set(ends))>1)
                        if not equal:
                            value["different_physical"]+=1;value["max_distances_m"].append(mx)
                    if d!=3 or extra!=0 or equal:continue
                    decisions=[]
                    for origin in (a,b):
                        decisions.append({"start":str(tok[seq[origin]]),"request_path":tok[seq[origin:t+1]].tolist(),
                                          "issued_slots":rollout[origin,origin:t+1].astype(int).tolist()})
                    detailed.append({"target":str(tok[i]),"four_identical_request_tokens":tok[seq[t-3:t+1]].tolist(),
                                     "eligible_starts":last+1,"start_separation_ticks":abs(b-a),
                                     "attainable_slots":np.unique(ends).astype(int).tolist(),"four_second_max_xy_m":mx,
                                     "max_yaw_radians_for_this_pair":yaw,"native_comparisons_exact":exact.get(i),
                                     "histories":decisions})
    final={}
    for (d,extra,k),z in stats.items():
        dist=z.pop("max_distances_m")
        z["max_distance_median_p95_max"]=np.quantile(dist,[.5,.95,1]).tolist() if dist else None
        z["more_than_one_metre"]=int(np.sum(np.asarray(dist)>1.))
        final[f"depth{d}-{'earlier' if extra else 'inclusive'}-{k}"]=z
    detailed.sort(key=lambda d:(d["four_second_max_xy_m"],d["target"]))
    example=detailed[(len(detailed)-1)//2] if detailed else None
    return ({"registered":sha(REG),"online_requests_reproduced":reproduced,"sources":sources,"by_condition":final,
             "minimum_unbroken_edges_to_one_command_histogram":dict(zip(*[x.astype(int).tolist() for x in np.unique(depth_needed,return_counts=True)],strict=True)),
             "median_witness":example},detailed)


def main():
    OUT.mkdir(exist_ok=True)
    rows={}
    for scope in ("TUNE-dev","TUNE-confirmation","TEST"):
        for b in ("01","04"):
            key=f"VLA-{scope}-{b}"
            rows[key],witness=measure(own(scope,b),False)
            atomic_json(OUT/(key+"-witnesses.json"),witness)
    rows["World4Scorer"],witness=measure(public(),True)
    atomic_json(OUT/"World4Scorer-witnesses.json",witness)
    atomic_json(OUT/"results.json",{"status":"PASS","groups":rows,"scope":"same native sensors, hidden start at a real observed tick, no resets on final three edges"})
    for name,r in rows.items():print(name,r["by_condition"]["depth3-inclusive-all"],flush=True)


if __name__=="__main__":main()
