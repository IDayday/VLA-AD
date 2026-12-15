"""Isolate old probe information from the same old privileged trajectory prior."""
import argparse

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from natural_sparse_student import CHOICES, GEOMETRY, OUT, PROBE, TARGET, TASK, TEST, TRAIN, candidates, digest, index, manifest, read
from natural_sparse_student_eval import paired_interval, within_scene_auc
from feedback_data import save_json


def fit_predict():
    prior=read(OUT/"source-prior-only.json")
    zero={r["token"]:np.asarray(r["certificate"]) for r in prior["rows"]}
    core=index(GEOMETRY/"target-truth.json")
    mix=index(GEOMETRY/"mix/target-truth.json")
    old_four_core=index(GEOMETRY/"blind-predictions.json")
    old_four_mix=index(GEOMETRY/"mix/blind-predictions.json")
    xrows=[];yrows=[];weights=[]
    extra=0
    for token,_ in manifest(TRAIN):
        x,_,_,fp=candidates(TRAIN,token)
        assert len(set(fp))==23
        y=np.asarray(core[token]["contact"]+mix[token]["contact"],dtype=int)
        cert=zero[token]
        assert cert.shape==(19,)
        baseline=np.r_[old_four_core[token]["predictions"]["B_fine"]["certificate"],
                       old_four_mix[token]["predictions"]["B_fine"]["certificate"]]
        assert np.all(baseline[cert!=0]==cert[cert!=0])
        assert np.all((cert[cert!=0]==1)==y[TARGET][cert!=0])
        keep=np.zeros(23,dtype=bool)
        keep[PROBE]=True
        keep[TARGET]=cert!=0
        extra+=np.count_nonzero((baseline!=0)&(cert==0))
        xrows.append(x[keep]);yrows.append(y[keep])
        weights.append(np.full(keep.sum(),1/keep.sum()))
    model=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=5,random_state=20261201,n_jobs=1)
    model.fit(np.vstack(xrows),np.concatenate(yrows),sample_weight=np.concatenate(weights))
    dest=OUT/"prior-control-model.joblib"
    joblib.dump(model,dest,compress=2)
    pred=np.load(OUT/"predictions.npz")
    new=[]
    for token in pred["ids"]:
        x,_,_,_=candidates(TEST,token)
        new.append(model.predict_proba(x)[:,list(model.classes_).index(1)])
    risk=np.stack(new)
    choice=CHOICES[np.argmax(((1-risk)*pred["arc"])[:,CHOICES],axis=1)]
    arr=OUT/"prior-control-predictions.npz"
    np.savez_compressed(arr,ids=pred["ids"],risk=risk,choice=choice)
    save_json(OUT/"prior-control-lock.json",{"scope":"post-hoc source attribution, unchanged input features and learner",
              "source_zero_cert_sha256":digest(OUT/"source-prior-only.json"),"source_labels_with_zero_count":sum(len(v) for v in yrows),
              "extra_four_beyond_zero":int(extra),"purchased_previous_labels":384,"model_sha256":digest(dest),
              "new_predictions_sha256":digest(arr),"original_blind_predictions_sha256":digest(OUT/"predictions.npz")})


def evaluate():
    lock=read(OUT/"prior-control-lock.json")
    assert lock["new_predictions_sha256"]==digest(OUT/"prior-control-predictions.npz")
    a=np.load(OUT/"prior-control-predictions.npz")
    f=np.load(OUT/"predictions.npz")
    assert np.array_equal(a["ids"],f["ids"])
    j=list(f["methods"]).index("four_plus_cert")
    fg=index(TASK/"results/natural-observed-prior/student-targets.json")
    evaluated=index(TEST/"mixed-menu/scored-rows.json")
    labels=np.asarray([fg[t]["contact"] for t in a["ids"]],dtype=bool)
    official=np.array([evaluated[t]["scores_0_100"] for t in a["ids"]])
    lookup={k:i for i,k in enumerate(CHOICES)}
    ix=np.arange(len(a["ids"]))
    results={}
    for name,risk,chosen in (("four_plus_zero_prior",a["risk"],a["choice"]),
                             ("four_plus_four_conditioned",f["risk"][:,j],f["selected"][:,j])):
        picks=np.array([lookup[q] for q in chosen])
        results[name]={"auc":np.array([within_scene_auc(u[TARGET],v[TARGET]) for u,v in zip(risk,labels)]),
                       "brier":((risk[:,TARGET]-labels[:,TARGET])**2).mean(1),
                       "pdms":official[ix,picks,0],"at_fault":(official[ix,picks,1]<100).astype(float)}
    first,second=results.values()
    ci=lambda m:paired_interval(m,f["groups"])
    summary={"source":lock,"prior_only":{k:ci(v) for k,v in first.items()},
             "four_conditioned":{k:ci(v) for k,v in second.items()},
             "four_conditioned_minus_same_prior":{k:ci(second[k]-v) for k,v in first.items()},
             "test_choices_changed":int(np.count_nonzero(a["choice"]!=f["selected"][:,j]))}
    save_json(OUT/"prior-control-summary.json",summary)
    print(summary["four_conditioned_minus_same_prior"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit-predict","evaluate"))
    args=cli.parse_args()
    fit_predict() if args.stage=="fit-predict" else evaluate()
