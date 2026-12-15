"""Read a frozen native Qwen observation once per world. Train a cost-aware motion auxiliary head."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from motion_within_pair_data import OUT,TASK,digest,load,native_menu,read,subset,write
from motion_within_pair_deploy import fit_export,verify_deployment

REFERENCE=("raw",False,4.,1.)
ALPHAS=(.1,1.,10.)
KS=(1.,4.,16.)
ARMS=("paired","point","shuffled","visual_paired","visual_point","direct_ridge")
CONFIG_KEYS=("reference","hard","k","alpha")


def tree(x,y):
    return ExtraTreesRegressor(n_estimators=128,min_samples_leaf=2,n_jobs=1,
                               random_state=6131).fit(x,y)


def advantages(data):
    return data["scores"][:,:,1]-data["scores"][:,:,0]


def outcome(data,choice,key="scores"):
    return np.take_along_axis(data[key],choice.astype(int)[...,None],axis=2)[:,:,0].mean(1)


def repeat(x):
    return np.repeat(x[:,None,:],2,axis=1)


def shuffled_indices(groups):
    # A circular shift of contiguous group blocks by the largest block cannot match a group to itself.
    rng=np.random.default_rng(4519)
    unique=rng.permutation(np.unique(groups))
    order=np.concatenate([rng.permutation(np.flatnonzero(groups==g)) for g in unique])
    gap=max(np.sum(groups==g) for g in unique)
    if 2*gap>len(groups):
        raise ValueError("Cannot make a bijection without matching a reconstruction to itself")
    ix=np.empty(len(order),int)
    ix[order]=np.roll(order,gap)
    assert np.all(groups!=groups[ix]) and len(set(ix))==len(ix)
    return ix


def standardized(train,test):
    n,d=train.shape[0],train.shape[-1]
    flat=train.reshape(-1,d).astype(float)
    mean=flat.mean(0)
    sd=flat.std(0)
    sd=np.where(sd>1.e-5,sd,1.)
    tr=np.clip((flat-mean)/sd,-8,8)/np.sqrt(d)
    te=np.clip((test.reshape(-1,d)-mean)/sd,-8,8)/np.sqrt(d)
    return tr,te


def blocks(dataset,representation):
    if representation=="visual":
        return [dataset["vision"]]
    if representation=="raw":
        return [dataset["hidden"],dataset["plan"]]
    if representation=="current":
        return [dataset["hidden"]-dataset["h0"][:,None,:],dataset["plan"]-dataset["p0"][:,None,:]]
    raise ValueError(representation)


def standardized_blocks(src,dest,ref,with_static=False):
    a,b=blocks(src,ref),blocks(dest,ref)
    if with_static:
        a.append(repeat(src["static"]))
        b.append(repeat(dest["static"]))
    return [np.concatenate(v,axis=1) for v in zip(*(standardized(x,z) for x,z in zip(a,b)))]


def config_list(arm):
    reps=("visual",) if arm.startswith("visual") else ("raw","current")
    ks=(0.,) if arm in ("point","visual_point","direct_ridge") else KS
    hards=(False,) if arm=="direct_ridge" else (False,True)
    return list(product(reps,hards,ks,ALPHAS))


def scores_for_grid(src,dest,configs_needed=None):
    if set(src["group"]) & set(dest["group"]):
        raise ValueError("Reconstruction leakage")
    n=len(src["id"])
    delta=advantages(src)
    conditional=tree(src["static"],delta).predict(dest["static"])
    default=np.repeat((conditional.mean(1)>0)[:,None],2,axis=1)
    ordinary_visual_x=np.concatenate((repeat(src["static"]),src["vision"]),axis=2)
    ordinary_visual_z=np.concatenate((repeat(dest["static"]),dest["vision"]),axis=2)
    direct=tree(ordinary_visual_x.reshape(2*n,-1),delta.ravel())
    base={"static":default,"native":dest["native"],"tracker":dest["tracker"],"flow":dest["flow"],
          "visual_tree":direct.predict(ordinary_visual_z.reshape(2*len(default),-1)).reshape(-1,2)>0}
    x,z=standardized_blocks(src,dest,"raw")
    d=src["hidden"].shape[-1]
    pca=PCA(n_components=min(16,2*n),svd_solver="randomized",random_state=14).fit(x[:,:d])
    x_tree=np.column_stack((repeat(src["static"]).reshape(2*n,-1),pca.transform(x[:,:d]),x[:,d:]))
    z_tree=np.column_stack((repeat(dest["static"]).reshape(2*len(default),-1),pca.transform(z[:,:d]),z[:,d:]))
    base["native_tree"]=tree(x_tree,delta.ravel()).predict(z_tree).reshape(-1,2)>0
    idx=shuffled_indices(src["group"])
    side=np.tile([-1.,1.],n)
    options={}
    # Fit in the dual with explicit group-average / pair-difference coordinates.
    # Pair-contrast loss is ||D(f-y)||² * k, D=(one_hot_fast - one_hot_slow)/sqrt(2).
    for arm in ARMS:
        configs=config_list(arm) if configs_needed is None else sorted(set(configs_needed[arm]))
        response=delta.ravel() if arm=="direct_ridge" else side
        for ref in sorted({c[0] for c in configs}):
            x,z=standardized_blocks(src,dest,ref,arm=="direct_ridge")
            # Balanced training means make the raw-scale intercept unpenalized.
            mu=x.mean(0);x=x-mu;z=z-mu
            K=x@x.T
            Kz=z@x.T
            identity=np.eye(2*n)
            y=response-response.mean()
            p0=np.arange(0,2*n,2)
            p1=2*(idx if arm=="shuffled" else np.arange(n))+1
            # For invertible positive W = I + k D.T D, solve (K + alpha W^-1)a = y.
            # The rows of D are orthonormal, so W^-1=I-k/(1+k) D.T D.
            for k in sorted({c[2] for c in configs if c[0]==ref}):
                penalty=identity.copy()
                frac=.5*k/(1+k)
                penalty[p0,p0]-=frac;penalty[p1,p1]-=frac
                penalty[p0,p1]+=frac;penalty[p1,p0]+=frac
                for alpha in sorted({c[3] for c in configs if c[0]==ref and c[2]==k}):
                    dual=solve(K+alpha*penalty,y,assume_a="pos",check_finite=False)
                    signed=(Kz@dual+response.mean()).reshape(-1,2)
                    for hard in (False,True):
                        config=(ref,hard,k,alpha)
                        if config not in configs:continue
                        if arm=="direct_ridge":
                            choose=signed>0
                        else:
                            p=(signed>0).astype(float) if hard else np.clip((1+signed)/2,0,1)
                            choose=(1-p)*conditional[:,0,None]+p*conditional[:,1,None]>0
                        options[arm,config]=(choose,signed)
    return base,options


def select(dev):
    all_out={}
    for f in (0,1,2):
        train=subset(dev,dev["fold"]!=f)
        dest=subset(dev,dev["fold"]==f)
        _,rows=scores_for_grid(train,dest)
        for key,(choice,_) in rows.items():
            all_out.setdefault(key,[]).extend(outcome(dest,choice).tolist())
    best,results={},[]
    for arm in ARMS:
        options=config_list(arm)
        # Enforce the stated deterministic tie break independent of grid traversal order.
        def rank(cfg):
            reference,hard,k,alpha=cfg
            return (-np.mean(all_out[arm,cfg]),int(reference=="current"),int(hard),k,-alpha)
        chosen=min(options,key=rank)
        best[arm]=list(chosen)
        results.extend(dict(arm=arm,**dict(zip(CONFIG_KEYS,c)),score_pp=float(np.mean(all_out[arm,c])))
                       for c in options)
    return best,results


def source_hashes():
    files=["src/motion_within_pair.py","src/motion_within_pair_data.py","src/motion_within_pair_deploy.py","notes/paired-supervision-design.md",
           "src/motion_observed.py","src/world_action_menu.py","src/world_pair_physics.py"]
    return {f:digest(TASK/f) for f in files}


def freeze():
    if (OUT/"freeze.json").exists():
        raise RuntimeError("Configuration already frozen")
    dev=load("constant",{0,1,2})
    best,grid=select(dev)
    write(OUT/"development-grid.json",grid)
    payload={"source_sha256":source_hashes(),"dev_n":len(dev["id"]),"training_groups":sorted(set(dev["group"])),
             "training_states":dev["id"].tolist(),"chosen":best,"grid_sha256":digest(OUT/"development-grid.json")}
    write(OUT/"freeze.json",payload)
    print("Frozen",best,flush=True)


def locked_models(best):
    todo={k:[tuple(v)] for k,v in best.items()}
    ref,hard,k,alpha=best["paired"]
    todo["paired"].append(REFERENCE)
    todo["point"].append((REFERENCE[0],REFERENCE[1],0.,REFERENCE[3]))
    todo["shuffled"].append(REFERENCE)
    todo["point"].append((ref,hard,0.,alpha))
    todo["shuffled"].append((ref,hard,k,alpha))
    return todo


def predict(src,dest,best):
    base,rows=scores_for_grid(src,dest,locked_models(best))
    pred={k:(v,None) for k,v in base.items()}
    for arm in ARMS:
        pred[arm]=rows[arm,tuple(best[arm])]
    ref,hard,k,a=best["paired"]
    pred["reference"]=rows["paired",REFERENCE]
    pred["reference_point"]=rows["point",(REFERENCE[0],REFERENCE[1],0.,REFERENCE[3])]
    pred["reference_shuffled"]=rows["shuffled",REFERENCE]
    pred["point_matched"]=rows["point",(ref,hard,0.,a)]
    pred["shuffled_matched"]=rows["shuffled",(ref,hard,k,a)]
    return pred


def cohort(dev,dest,best,name):
    outputs={}
    audits=[]
    for fold in sorted(set(dest["fold"])):
        ix=dest["fold"]==fold
        src=subset(dev,dev["fold"]!=fold)
        test=subset(dest,ix)
        rows=predict(src,test,best)
        audits.append({"fold":int(fold),"fit_ids":src["id"].tolist(),"fit_groups":sorted(set(src["group"])),
                       "test_ids":test["id"].tolist(),"test_groups":sorted(set(test["group"]))})
        for key,(choices,signed) in rows.items():
            if key not in outputs:
                outputs[key]=[np.zeros((len(dest["id"]),2),dtype=bool),
                              None if signed is None else np.zeros((len(dest["id"]),2))]
            outputs[key][0][ix]=choices
            if signed is not None:outputs[key][1][ix]=signed
    output={"id":dest["id"],"parent":dest["parent"],"group":dest["group"],"fold":dest["fold"],
            "reward":dest["scores"],"contact":dest["contact"],"timing":dest["timing"],"center_timing":dest["center_timing"]}
    for k,(a,u) in outputs.items():
        output["choice_"+k]=a
        if u is not None:output["signed_"+k]=u
    np.savez_compressed(OUT/(name+"-predictions.npz"),**output)
    write(OUT/(name+"-splits.json"),audits)
    unique,inv=np.unique(dest["group"],return_inverse=True)
    ng=len(unique);n=len(inv)
    weights=np.random.default_rng(91381).multinomial(ng,np.full(ng,1/ng),size=5000)
    sizes=np.bincount(inv)
    def ci(values):
        v=np.asarray(values)
        draws=(weights@np.bincount(inv,weights=v,minlength=ng))/(weights@sizes)
        return [float(v.mean()),*np.quantile(draws,[.025,.975]).tolist()]
    reward=dest["scores"]
    fixed=reward.mean(1).max(1)
    perfect=reward.max(2).mean(1)
    diff=advantages(dest)
    reversal=diff.prod(1)<0
    report={"n":n,"groups":ng,"strict_reversals":int(reversal.sum()),"oracle_static":ci(fixed),
            "oracle_world":ci(perfect),"oracle_opportunity":ci(perfect-fixed),"methods":{},
            "native_cost_mean_s":dict(zip(("preprocess","language","rl"),dest["timing"].mean((0,1)).tolist())),
            "center_cost_mean_s":dict(zip(("preprocess","language","rl"),dest["center_timing"].mean(0).tolist()))}
    h_delta=np.linalg.norm(dest["hidden"][:,1]-dest["hidden"][:,0],axis=-1)
    h_ref=np.linalg.norm(dest["hidden"]-dest["h0"][:,None,:],axis=-1).mean(1)
    nonzero=h_ref>1e-10
    report["embedding_checks"]={"identical_historical_pair_count":int(np.sum(h_delta==0)),
        "identical_plan_pair_count":int(np.sum(np.all(dest["plan"][:,0]==dest["plan"][:,1],axis=1))),
        "history_pair_l2_mean":ci(h_delta),"history_to_current_l2_mean":ci(h_ref),
        "pair_to_current_ratio_median_on_nonzero":float(np.median(h_delta[nonzero]/h_ref[nonzero]))}
    paired=outcome(dest,outputs["paired"][0])
    for key,(choice,u) in outputs.items():
        value=outcome(dest,choice)
        switched=choice[:,0]!=choice[:,1]
        result={"score":ci(value),"paired_minus_this":ci(paired-value),"vs_static_oracle":ci(value-fixed),
                "vs_trained_static":ci(value-outcome(dest,outputs["static"][0])),
                "contact":ci(outcome(dest,choice,"contact")),"switches":int(switched.sum()),
                "both_right_on_reversal":int(np.all(choice[reversal]==reward[reversal].argmax(2),axis=1).sum()),
                "switch_on_nonreversal":int((switched & ~reversal).sum())}
        if u is not None and key!="direct_ridge":
            result["terminal_class_accuracy"]=ci(np.mean((u>0)==np.array([False,True]),axis=1))
            result["within_pair_ordering"]=ci((u[:,1]>u[:,0])+.5*(u[:,1]==u[:,0]))
        result["reference_minus_this"]=ci(outcome(dest,outputs["reference"][0])-value)
        other=outputs["paired"][0]
        result["paired_minus_this_contact"]=ci(outcome(dest,other,"contact")-outcome(dest,choice,"contact"))
        if u is not None and key!="direct_ridge":
            own=(outputs["paired"][1]>0)==np.array([False,True])
            cmp=(u>0)==np.array([False,True])
            result["paired_minus_this_class_accuracy"]=ci(np.mean(own.astype(float)-cmp,axis=1))
        report["methods"][key]=result
    write(OUT/(name+"-summary.json"),report)
    print(name,n,ng,{k:np.round(v["score"][0],2) for k,v in report["methods"].items()},flush=True)


def confirm(stage):
    locked=read(OUT/"freeze.json")
    if locked["source_sha256"]!=source_hashes() or digest(OUT/"development-grid.json")!=locked["grid_sha256"]:
        raise RuntimeError("Frozen code, design, or grid changed")
    best=locked["chosen"]
    dev=load("constant",{0,1,2})
    assert dev["id"].tolist()==locked["training_states"]
    def export(train,target,tag,menu):
        for key,config in (("reference",REFERENCE),("paired",best["paired"])):
            stem="deploy-"+menu+"-"+key
            fit_export(train,config,tree(train["static"],advantages(train)),stem)
            with np.load(OUT/(tag+"-predictions.npz")) as f:
                verify_deployment(target,f["signed_"+key],f["choice_"+key],stem,menu)
    if stage=="export-native":
        native_dev=native_menu(dev)
        for key,config in (("reference",REFERENCE),("paired",best["paired"])):
            fit_export(native_dev,config,tree(native_dev["static"],advantages(native_dev)),"deploy-native-"+key)
        write(OUT/"native-source-export.json",{"source_groups":len(set(dev["group"])),"source_states":len(dev["id"]),
              "external_primary":"deploy-native-reference","source_fit_folds":[0,1,2],"reference":REFERENCE,
              "static_order":["ego6","current_detector6","candidate_xy16"],"winner":best["paired"]})
        return
    test=load("constant",{4})
    if stage in ("confirm","confirm-main") and not (OUT/"deploy-fixed-paired-check.json").is_file():
        cohort(dev,dev,best,"dev-oof")
        cohort(dev,test,best,"constant-fold4")
        export(dev,test,"constant-fold4","fixed")
    if stage=="confirm-main":return
    shift=load("endpoints",{0,1,2,3,4})
    if stage=="confirm":
        cohort(dev,shift,best,"endpoints-all")
        cohort(dev,subset(shift,shift["fold"]==4),best,"endpoints-fold4")

    if stage=="native-confirm":
        native_dev=native_menu(dev)
        native_test=native_menu(test)
        native_shift=native_menu(shift)
        cohort(native_dev,native_test,best,"native-constant-fold4")
        export(native_dev,native_test,"native-constant-fold4","native")
        cohort(native_dev,native_shift,best,"native-endpoints-all")
        cohort(native_dev,subset(native_shift,native_shift["fold"]==4),best,"native-endpoints-fold4")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["freeze","confirm","confirm-main","native-confirm","export-native"])
    with threadpool_limits(1):
        mode=p.parse_args().mode
        if mode=="freeze":freeze()
        elif mode in ("confirm","confirm-main"):
            import fcntl
            with (OUT/"confirmation.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                confirm(mode)
        else:confirm(mode)
