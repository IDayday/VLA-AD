"""Check finite Voronoi class certificates against actual same-state continuous driving actions."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

from offgrid_certificate import embed
from score_pack import digest

THRESHOLDS=(.50,.70,.85,.95)
EPS=1e-8

def radius_bounds(center,bank,q,threshold,separations):
    sq=((bank-center)**2).sum(1)
    high=q>=threshold
    if not high.any() or high.all():
        return 0,(0.,0.,0.)
    min_high=sq[high].min();min_low=sq[~high].min()
    if min_high+EPS>=min_low:
        return 1,(0.,0.,0.)
    h,b=np.flatnonzero(high),np.flatnonzero(~high)
    length=separations[np.ix_(h,b)]
    delta=(sq[b][None,:]-sq[h][:,None])/2
    margin=np.divide(delta,length,out=np.full_like(delta,-np.inf),where=length>EPS)
    strong=max(0.,float(margin.max(0).min()))
    simple=float((np.sqrt(min_low)-np.sqrt(min_high))/2)
    pair=margin[sq[h].argmin(),sq[b].argmin()]
    return 2,(strong,simple,float(pair))

def source(plan,version):
    folder=Path(f"runtime/proxy-certificate-{version}");info=json.loads((folder/"complete.json").read_text())
    vals=np.load(folder/"metrics.npy",mmap_mode="r");ids=np.load(folder/"candidate_ids.npy")
    tokens=np.load(folder/"tokens.npy")
    if (not np.array_equal(tokens,plan["tokens"]) or not np.array_equal(ids,np.broadcast_to(np.arange(256),ids.shape)) or
        vals.shape[:2]!=(len(tokens),256) or max(info["max_error_by_metric"].values())>1e-6):
        raise ValueError("Official TRAIN256 row or singleton parity mismatch")
    names=info["metric_names"];field="score" if version=="v1" else "score_no_ec"
    return vals[...,names.index(field)],digest(folder/"complete.json")

def interval(count,total,session):
    names,inv=np.unique(session,return_inverse=True)
    numer=np.bincount(inv,weights=count);denom=np.bincount(inv,weights=total)
    rng=np.random.default_rng(270721);sample=rng.integers(len(names),size=(1500,len(names)))
    a,b=numer[sample].sum(1),denom[sample].sum(1);valid=b>0
    return None if not valid.any() else np.quantile(a[valid]/b[valid],[.025,.975]).tolist()

def aggregate(rows,sessions):
    # Per-row records avoid treating 54 interventions from one scene as independent.
    x=np.asarray(rows,dtype=np.float64)
    membership=x[:,0]>=2
    certified,failed,pred_viol=x[:,2],x[:,3],x[:,4]
    use=certified>0
    return dict(all_scenes=len(x),nontrivial_scenes=int((x[:,0]>=1).sum()),
                high_nearest_and_positive_radius_scenes=int(membership.sum()),
                high_nearest_and_high_actual_center_scenes=int(x[:,1].sum()),
                effective_covered_scenes=int(use.sum()),encountered_sessions=int(len(np.unique(sessions[use]))),
                eligible_certified_actions=int(certified.sum()),violating_native_actions=int(failed.sum()),
                finite_proxy_violations=int(pred_viol.sum()),scenes_with_native_violation=int((failed>0).sum()),
                fraction_per_action=float(failed.sum()/certified.sum()) if use.any() else None,
                fraction_per_eligible_scene_mean=float((failed[use]/certified[use]).mean()) if use.any() else None,
                fraction_of_eligible_scenes_ever_violating=float((failed[use]>0).mean()) if use.any() else None,
                session_bootstrap_95_action_fraction=interval(failed,certified,sessions),
                session_bootstrap_95_scene_incidence=interval(failed>0,use,sessions),
                radius_quantiles=np.quantile(x[membership,5],[.1,.5,.9]).tolist() if membership.any() else None)

def main():
    p=argparse.ArgumentParser();p.add_argument("--labels",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    c=Path("manifests/physical-proxy-certificate/cohort.npz");plan=np.load(c)
    native_plan=json.loads((args.labels/"complete.json").read_text())
    path=args.labels/"panel.npz"
    if digest(path)!=native_plan["panel_sha256"] or native_plan["purpose"]!="primary_generator":raise ValueError("Unknown on-policy source")
    with np.load(path) as d:
        ri=plan["onpolicy_row"]
        if not np.array_equal(d["tokens"][ri],plan["tokens"]):raise ValueError("Frozen cohort mismatch")
        gt=d["returns_by_protocol"][ri]
        poses=embed(d["poses"][ri]);role=d["role"]
        valid=d["canonical"][ri]&d["geometry_nontrivial"][ri]&(role[None]>0)&(role[None]<3)
    clean_folder=Path("manifests/score-clean-4096-512")
    with np.load(clean_folder/"BANK.npz") as f:bank=embed(f["poses"])
    si=plan["clean_row"]
    with np.load(clean_folder/"TRAIN.npz") as f:ids=f["candidate_ids"][si]
    sep=cdist(bank,bank);versions={};per=[];sources={}
    for v_idx,v in enumerate(("v1","v2")):
        scores,full_hash=source(plan,v);sources[v]=full_hash
        clean_info=json.loads(Path("results/clean-labels/complete.json").read_text())
        field="score" if v=="v1" else "score_no_ec"
        src=np.load("results/clean-labels/"+v+"-TRAIN.npy",mmap_mode="r")
        names=clean_info["cohorts"][v+"-TRAIN"]["metric_names"]
        max_same=float(abs(src[si,:,names.index(field)]-scores[np.arange(len(si))[:,None],ids]).max())
        if max_same>1e-6:raise ValueError("New native 256 replay and preexisting 64 replay disagree")
        version={"same_64_replay_max_error":max_same,"sets":{}}
        for bank_size in (64,256):
            holder={}
            for i,action in enumerate(poses):
                chosen=ids[i] if bank_size==64 else np.arange(256)
                a=bank[chosen];q=scores[i,chosen];du=cdist(action,a)
                nearest=du.min(1);nearest_q=np.where(du<=nearest[:,None]+1e-10,q[None,:],np.inf).min(1)
                change=np.linalg.norm(action-action[0],axis=1)
                for threshold in THRESHOLDS:
                    kind,radii=radius_bounds(action[0],a,q,threshold,sep[np.ix_(chosen,chosen)])
                    for name,rad in zip(("all_bad_witnesses","half_distance_gap","nearest_pair_only"),radii):
                        proved=kind==2 and rad>EPS
                        for require_center in [True,False]:
                            eligible=proved and (not require_center or gt[i,0,v_idx]>=threshold)
                            region=valid[i]&(change+EPS<rad) if eligible else np.zeros_like(valid[i])
                            fail=(gt[i,:,v_idx]<threshold-EPS)&region
                            counter=(nearest_q<threshold-EPS)&region
                            if name!="nearest_pair_only" and counter.any():raise ValueError("Certified finite geometry contradicted")
                            key=(threshold,name,require_center)
                            record=(kind,float(proved and gt[i,0,v_idx]>=threshold),int(region.sum()),int(fail.sum()),int(counter.sum()),float(rad))
                            holder.setdefault(key,[]).append(record)
                            if name=="all_bad_witnesses" and require_center:
                                per.append((v_idx,bank_size,i,threshold,*record))
            version["sets"][str(bank_size)]={f"{t:g}/{name}/"+("center_pass" if require else "all_centers"):aggregate(val,plan["sessions"]) for (t,name,require),val in holder.items()}
        versions[v]=version
    np.savez_compressed(args.output/"per_scene.npz",columns=np.array(["version","bank","row","threshold","kind","true_center","actions","native_fail","proxy_fail","radius"]),rows=np.array(per),tokens=plan["tokens"],sessions=plan["sessions"])
    result=dict(scope="TRAIN",fixed_state=True,scenes=len(plan["tokens"]),protocols=versions,source_scored=sources,thresholds=THRESHOLDS,
                cohort_sha256=digest(c),onpolicy_panel_sha256=native_plan["panel_sha256"],per_scene_sha256=digest(args.output/"per_scene.npz"))
    (args.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    for v,vals in versions.items():
        for k,sets in vals["sets"].items():print(v,k,sets["0.85/all_bad_witnesses/center_pass"],flush=True)
if __name__=="__main__":main()
