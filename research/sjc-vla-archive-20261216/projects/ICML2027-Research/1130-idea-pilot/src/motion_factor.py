"""Freeze source-only crossed-history policies and apply them once to each held-out world."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from motion_factor_data import OUT,TASK,check_pairs,combine,digest,load,read,subset,worlds,write
from motion_factor_model import RidgePolicy,fit_models,predict

MENUS=("native","fixed")
PROFILES=("constant","endpoints","late")
FITS=(0,1,2,4)


def hashes():
    paths=["results/motion-factor/design.md","src/motion_observed.py","src/motion_within_pair_data.py",
           "src/world_action_menu.py","src/world_pair_physics.py"]
    paths += [str(p.relative_to(TASK)) for p in sorted((TASK/"src").glob("motion_factor*.py"))]
    return {p:digest(TASK/p) for p in paths}


def dedup_bases(models):
    # Several controls intentionally use the very same one-world basis. Keep one serialized copy.
    pool={}
    done=set()
    def visit(m):
        if not isinstance(m,RidgePolicy) or id(m) in done:return
        done.add(id(m))
        for v in (m.kernel.center,m.kernel.scale,m.kernel.basis):
            for k,z in v.items():
                key=(k,z.shape,str(z.dtype),z.tobytes().__hash__())
                if key in pool and np.array_equal(pool[key],z):v[k]=pool[key]
                else:pool[key]=z
        if m.aux is not None:visit(m.aux)
    for m in models.values():visit(m)


def freeze():
    if (OUT/"frozen.json").is_file():raise RuntimeError("Already frozen")
    record={"sources_sha256":hashes(),"menus":list(MENUS),"primary":"native slow/fast mean reward, late 73; fusion_paired minus fusion_point","models":{}}
    for menu in MENUS:
        source=combine(load("constant",{0,1,2},menu),load("endpoints",{0,1,2},menu))
        check_pairs(source)
        np.testing.assert_equal([np.sum(source["profile"]=="constant"),np.sum(source["profile"]=="endpoints")],[119,45])
        for f in FITS:
            fit=subset(source,source["fold"]!=f)
            models=fit_models(fit)
            dedup_bases(models)
            path=OUT/f"{menu}-fit-excluding-{f}.joblib"
            joblib.dump(models,path,compress=2)
            record["models"][path.name]={"sha256":digest(path),"kind":menu,
                "fit_states":fit["id"].tolist(),"fit_groups":sorted(set(fit["group"])),
                "folds":sorted(int(j) for j in set(fit["fold"])),"excluded_fold":f}
            if f==4:
                export=OUT/f"{menu}-single-world.joblib"
                joblib.dump(models["fusion_paired"],export,compress=2)
                record[menu+"_export_sha256"]=digest(export)
            print("fit",menu,f,len(fit["id"]),len(set(fit["group"])),flush=True)
    write(OUT/"frozen.json",record)


def outcome(d,a,k):
    return np.take_along_axis(d[k],a[:,:,None].astype(int),axis=2)[:,:,0].mean(1)


def summarize(d,scores):
    methods={k:v>0 for k,v in scores.items()}
    methods["native_quantized"]=d["native"].astype(bool)
    n=len(d["id"]);g,inv=np.unique(d["group"],return_inverse=True)
    ng=len(g);w=np.random.default_rng(59319).multinomial(ng,np.full(ng,1/ng),size=5000);size=np.bincount(inv)
    def ci(val):
        boot=(w@np.bincount(inv,weights=val))/(w@size)
        return [float(np.mean(val)),*np.quantile(boot,[.025,.975]).tolist()]
    delta=d["scores"][:,:,1]-d["scores"][:,:,0]
    reversal=delta[:,0]*delta[:,1]<0
    best_fixed=d["scores"].mean(1).max(1)
    oracle=d["scores"].max(2).mean(1)
    full=outcome(d,methods["fusion_paired"],"scores")
    pt=outcome(d,methods["fusion_point"],"scores")
    out={"cases":n,"groups":ng,"strict_reversals":int(reversal.sum()),"best_static":ci(best_fixed),
        "physical_opportunity":ci(oracle-best_fixed),"model_cost":{"three_view_cpu_flow_seconds":ci(d["multi_cost"].mean(1)),
        "history_qwen_seconds":ci(d["qwen_cost"].sum(2).mean(1))},"methods":{}}
    for k,a in methods.items():
        r=outcome(d,a,"scores")
        change=a[:,1]!=a[:,0]
        v={"score":ci(r),"vs_static_tree":ci(r-outcome(d,methods["static_tree"],"scores")),
           "vs_best_fixed":ci(r-best_fixed),"paired_minus_this":ci(full-r),"point_minus_this":ci(pt-r),
           "contact":ci(outcome(d,a,"contact")),"switches":int(change.sum()),
           "correct_both_strict_reversals":int(np.sum(np.all(a==(delta>0),axis=1)&reversal)),
           "switches_on_nonreversal":int(np.sum(change &~reversal))}
        if k in scores:
            pred=scores[k]*100
            v["advantage_mae"]=ci(np.abs(pred-delta).mean(1))
            v["predicted_fast_minus_slow_delta"]=ci(pred[:,1]-pred[:,0])
        out["methods"][k]=v
    for kind in ("speed","action_proxy"):
        p=outcome(d,methods[kind+"_paired"],"scores");u=outcome(d,methods[kind+"_point"],"scores")
        out[kind+"_paired_minus_matched_point"]=ci(p-u)
    return out


def evaluate(profile):
    frozen=read(OUT/"frozen.json")
    assert hashes()==frozen["sources_sha256"]
    for menu in MENUS:
        d=load(profile,{4} if profile=="constant" else set(range(5)),menu)
        by_fold={};lineage=[]
        for f in sorted(set(d["fold"])):
            fold=int(f);trained_excl=fold if fold in (0,1,2) else 4
            path=OUT/f"{menu}-fit-excluding-{trained_excl}.joblib"
            info=frozen["models"][path.name];assert digest(path)==info["sha256"]
            batch=subset(d,d["fold"]==f)
            assert not set(batch["group"])&set(info["fit_groups"])
            models=joblib.load(path)
            y=predict(models,batch)
            # Each test vector passed alone must produce exactly the same action as the batch code.
            x=worlds(batch);solo=[]
            for i in range(len(x["static"])):
                solo.append(models["fusion_paired"].single_world(**{k:v[i] for k,v in x.items()}))
            signed,select=np.asarray(solo).T
            raw=y["fusion_paired"].ravel()
            err=float(np.max(np.abs(signed-raw)))
            assert err<1e-8 and np.array_equal(select,raw>0)
            for k,v in y.items():
                if k not in by_fold:by_fold[k]=np.zeros((len(d["id"]),2))
                by_fold[k][d["fold"]==f]=v
            lineage.append({"eval_fold":fold,"test_ids":batch["id"].tolist(),"test_groups":sorted(set(batch["group"])),
                           "model_archive":path.name,"fit_groups_sha256":info["sha256"],"single_world_decisions":len(raw),
                           "max_abs_deployment_shift":err})
        np.savez_compressed(OUT/f"{menu}-{profile}-predictions.npz",
                 **{k:d[k] for k in ("id","parent","fold","group","native","scores","contact")},
                 **{"adv_"+k:v for k,v in by_fold.items()})
        write(OUT/f"{menu}-{profile}-lineage.json",lineage)
        results={}
        masks={"full":np.ones(len(d["id"]),dtype=bool)}
        if profile!="constant":masks["fold4"]=d["fold"]==4
        for name,ix in masks.items():
            batch=subset(d,ix)
            results[name]=summarize(batch,{k:v[ix] for k,v in by_fold.items()})
            v=results[name]["methods"]
            print(menu,profile,name,len(batch["id"]),
                  "paired,point,shuffled,rgb_tree",*["%.3f"%v[k]["score"][0] for k in
                    ("fusion_paired","fusion_point","fusion_shuffled","rgb_tree")],flush=True)
        write(OUT/f"{menu}-{profile}-summary.json",results)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("freeze",*PROFILES))
    args=ap.parse_args()
    with threadpool_limits(1):
        if args.stage=="freeze":freeze()
        else:evaluate(args.stage)
