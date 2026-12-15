"""Learn the same deployable VLA candidate critic under different, auditable simulator budgets."""
import argparse
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from feedback_data import TASK,save_json,save_arrays
from motion_clearance import BASE,DirectCritic,critic_features,geometry,static_input
from motion_clearance_eval import PROFILES,file_hash,obs_speeds
from motion_evidence import ci_factory
from motion_label_transport import ACTIONS,OUT as TEACHER,SAFE,UNKNOWN,HIT,certify,geometry_states,initial_mask
from motion_observed import read

OUT=TASK/"results/motion-certificate-student"
RANDOM_REPEATS=8
FAMILIES=("all","without_il")
MENUS={"il3":np.arange(2,5),"rl2":np.arange(5,7),"native5":np.arange(2,7),
       "dense":np.r_[0,1,np.arange(7,len(ACTIONS))],"entire":np.arange(len(ACTIONS))}


def arrays(path):
    with np.load(path,allow_pickle=False) as opened:return {k:opened[k] for k in opened.files}


def oracle_bank():
    p=arrays(TEACHER/"blind-features.npz")
    b=arrays(TEACHER/"blind-predictions.npz")
    truth=arrays(TEACHER/"verified-contacts.npz")
    if not np.array_equal(p["id"],b["id"]) or not np.array_equal(p["id"],truth["id"]):raise ValueError("Teacher bank identity mismatch")
    if list(b["actions"])!=list(ACTIONS):raise ValueError("Action dictionary mismatch")
    return p,b,truth["actual"]


def row_masks(states,probes,initial,reps,allowed,ask,ident):
    # A physical query is charged per world and per distinct control sequence.
    reps=np.asarray(reps)
    pool=[(w,a) for a in allowed if reps[a]==a and a>=2 for w in range(2)]
    known={(w,a):int(probes[w,a]) for a in (0,1) for w in (0,1)}
    alive=initial_mask(states,probes)
    def table(result,verified):
        tab=np.zeros_like(initial)
        for a in allowed:
            real=int(reps[a])
            for w in range(2):tab[w,a]=verified.get((w,real),int(result[w,real]))
        return tab
    zeros=np.zeros_like(initial)
    only4=table(zeros,known)
    free=table(initial,known)
    paid=[]
    for _ in range(4):
        result=certify(states,alive)
        missing=[p for p in pool if p not in known and result[p]==UNKNOWN]
        if not missing:break
        def priority(cell):
            opt=states[cell][alive]
            a,b=np.count_nonzero(opt==SAFE),np.count_nonzero(opt==HIT)
            return min(a,b),a+b
        request=max(missing,key=priority)
        outcome=ask(*request);paid.append(request);known[request]=outcome
        alive &= states[request]!=-outcome
    pred=certify(states,alive)
    active=table(pred,known);access=table(zeros,known)
    missing=[p for p in pool if p not in known and pred[p]==UNKNOWN]
    for request in missing:known[request]=ask(*request)
    complete=table(pred,known)
    cost=len(paid)+len(missing)
    output={"four":only4,"free":free,"active_access":access,"active_expanded":active,"complete":complete}
    for repeat in range(RANDOM_REPEATS):
        rng=np.random.default_rng(int.from_bytes(sha256(f"{ident}:native-budget:{repeat}".encode()).digest()[:8],"big"))
        sample=rng.permutation(len(pool))[:cost]
        values={(w,a):int(probes[w,a]) for a in (0,1) for w in (0,1)}
        for i in sample:
            request=pool[i];values[request]=ask(*request)
        output[f"random{repeat}"]=table(zeros,values)
    return output,(4,4+len(paid),4+cost,4+len(pool))


def prepare():
    p,b,truth=oracle_bank()
    train=np.flatnonzero(p["fold"]<3)
    rows={fam:{} for fam in FAMILIES}
    bills={fam:[] for fam in FAMILIES}
    for i in train:
        states=geometry_states(p["paths"][i],p["speeds"][i])
        for fam in FAMILIES:
            allowed=[a for a in range(len(ACTIONS)) if fam=="all" or not 2<=a<5]
            def ask(w,a):
                if a not in allowed:raise ValueError("Unlabelled action family accessed")
                return int(truth[i,w,a])
            masks,cost=row_masks(states,p["probes"][i],b["prediction"][i],b["representative"][i],
                                 allowed,ask,str(p["id"][i])+fam)
            gold=np.zeros_like(masks["complete"])
            gold[:,allowed]=truth[i][:,allowed]
            if not np.array_equal(masks["complete"],gold):raise ValueError("The complete teacher differs from exhaustive labels")
            if not np.all(masks["free"][masks["free"]!=0]==gold[masks["free"]!=0]):raise ValueError("Wrong inferred training label")
            for name,y in masks.items():
                if name not in rows[fam]:rows[fam][name]=[]
                rows[fam][name].append(y)
            bills[fam].append(cost)
    for fam in FAMILIES:
        save_arrays(OUT/f"{fam}-training-labels.npz",id=p["id"][train],group=p["group"][train],fold=p["fold"][train],
                    source_indices=train,cost=np.asarray(bills[fam]),**{k:np.stack(v) for k,v in rows[fam].items()})
    save_json(OUT/"training-audit.json",{"cases":len(train),"reconstructions":len(set(p["group"][train])),
        "folds":[0,1,2],"features_sha256":file_hash(TEACHER/"blind-features.npz"),
        "certificates_sha256":file_hash(TEACHER/"blind-predictions.npz"),"code_sha256":file_hash(__file__),
        "complete_equals_privileged_oracle":True,"random_repeats":RANDOM_REPEATS,
        "cost_columns":["initial","initial_plus_priority","initial_plus_priority_plus_fallback","all_unique"]})


def train_models(fam):
    labels=arrays(OUT/f"{fam}-training-labels.npz")
    p=arrays(TEACHER/"blind-features.npz")
    reps=arrays(TEACHER/"blind-predictions.npz")["representative"]
    cases={c["id"]:c for c in read(BASE/"manifest.json")["cases"]}
    features=[]
    for i in labels["source_indices"]:
        x=static_input(cases[str(p["id"][i])],"ssdlite")
        features.append(critic_features(x,p["paths"][i],p["speeds"][i]))
    features=np.stack(features)
    unique=np.stack([reps[i]==np.arange(len(ACTIONS)) for i in labels["source_indices"]])
    names=[n for n in labels if n not in ("id","group","fold","source_indices","cost")]
    for key in ("omit0","omit1","omit2","dev"):
        ix=np.ones(len(unique),bool) if key=="dev" else labels["fold"]!=int(key[-1])
        trained={}
        stats={}
        for name in names:
            y=labels[name][ix]
            mask=(y!=UNKNOWN)&unique[ix,None,:]
            # Every physical current state contributes equal weight, even if its labels were easier to infer.
            per_case=mask.sum((1,2))
            w=np.broadcast_to(1./np.maximum(per_case,1)[:,None,None],mask.shape)[mask]
            tree=ExtraTreesRegressor(n_estimators=112,min_samples_leaf=3,max_depth=9,n_jobs=1,random_state=2391)
            tree.fit(features[ix][mask],(y[mask]==HIT).astype(float),sample_weight=w)
            trained[name]=DirectCritic(tree)
            stats[name]={"unique_training_labels":int(mask.sum()),"cases":int(ix.sum())}
        path=OUT/"models"/fam/(key+".joblib");path.parent.mkdir(parents=True,exist_ok=True)
        joblib.dump(trained,path,compress=3)
        save_json(path.with_suffix(".json"),{"source_groups":sorted(set(labels["group"][ix])),"methods":stats,
                 "sha256":file_hash(path),"average_source_calls":labels["cost"][ix].mean(0).tolist()})


def evaluate_bank(profile,fam):
    p=arrays(TEACHER/"blind-features.npz")
    index={k:i for i,k in enumerate(p["id"])}
    cases=read(PROFILES[profile])["cases"]
    fits={k:joblib.load(OUT/"models"/fam/(k+".joblib")) for k in ("omit0","omit1","omit2","dev")}
    predictions={}
    oracle_speed={}
    for i,c in enumerate(cases):
        ix=index[c.get("parent_id",c["id"])]
        x=static_input(c,"ssdlite");paths=p["paths"][ix]
        byworld=obs_speeds(c,x,"ssdlite",profile)
        observed=byworld["history"];v_true=p["speeds"][ix]
        support=np.unique(np.r_[observed[0][0],observed[1][0],v_true])
        fold=c["fold"];suite=fits[f"omit{fold}" if fold<3 else "dev"]
        for name,scorer in suite.items():
            if name not in predictions:
                predictions[name]=np.empty((len(cases),2,len(ACTIONS)));oracle_speed[name]=np.empty_like(predictions[name])
            risk=scorer.risk(x,paths,support)
            predictions[name][i]=np.stack([w@risk[np.searchsorted(support,v)] for v,w in observed])
            oracle_speed[name][i]=risk[np.searchsorted(support,v_true)]
    folder=OUT/"predictions";folder.mkdir(parents=True,exist_ok=True)
    save_arrays(folder/f"{fam}-{profile}.npz",id=np.array([c["id"] for c in cases]),group=np.array([c["group"] for c in cases]),
                fold=np.array([c["fold"] for c in cases]),parent=np.array([c.get("parent_id",c["id"]) for c in cases]),
                **predictions,**{"known_speed_"+n:v for n,v in oracle_speed.items()})


def evaluate_scores(profile,fam):
    pred=arrays(OUT/"predictions"/f"{fam}-{profile}.npz")
    p,_,actual=oracle_bank();lookup={k:i for i,k in enumerate(p["id"])}
    ix=np.array([lookup[k] for k in pred["parent"]])
    hit=actual[ix]==HIT
    distance=np.linalg.norm(np.diff(p["paths"][ix,:,:,:2],axis=2),axis=3).sum(2)
    summary={}
    for menu,a in MENUS.items():
        metrics={}
        d=distance[:,a];y=hit[:,:,a];rr=(~y)*d[:,None,:]
        scaled=100*rr/d.max(1)[:,None,None]
        for name,risk in pred.items():
            if risk.ndim!=3:continue
            risk=risk[:,:,a]
            action=np.argmax((1-risk)*d[:,None,:],axis=2)
            idx=(np.arange(len(y))[:,None],np.arange(2)[None,:],action)
            metrics[name]=np.stack((scaled[idx].mean(1),rr[idx].mean(1),y[idx].mean(1),
                                    ((risk-y)**2).mean((1,2))),axis=1)
        for prefix in ("","known_speed_"):
            metrics[prefix+"random_mean"]=np.stack([metrics[prefix+f"random{i}"] for i in range(RANDOM_REPEATS)]).mean(0)
        out={}
        for pop,selected in (("group_oof",np.ones(len(y),bool)),("unfit34",pred["fold"]>=3),("fold4",pred["fold"]==4)):
            ci=ci_factory(pred["group"][selected]);s={}
            for m,v in metrics.items():
                if "random" in m and not m.endswith("_mean"):continue
                row={k:ci(v[selected,i]) for i,k in enumerate(("score","safe_metres","contact","brier"))}
                prefix="known_speed_" if m.startswith("known_speed_") else ""
                for base in ("four","active_access","random_mean"):
                    row["minus_"+base+"_pp"]=ci((v[:,0]-metrics[prefix+base][:,0])[selected])
                    row["minus_"+base+"_brier"]=ci((v[:,3]-metrics[prefix+base][:,3])[selected])
                s[m]=row
            out[pop]={"cases":int(selected.sum()),"groups":len(set(pred["group"][selected])),"methods":s}
        summary[menu]=out
    save_json(OUT/"evaluation"/f"{fam}-{profile}.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("prepare","train","predict","score"))
    p.add_argument("--family",choices=FAMILIES,default="all");p.add_argument("--profile",choices=PROFILES,default="constant")
    a=p.parse_args()
    if a.stage=="prepare":prepare()
    elif a.stage=="train":train_models(a.family)
    elif a.stage=="predict":evaluate_bank(a.profile,a.family)
    else:evaluate_scores(a.profile,a.family)
