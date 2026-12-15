"""Audit the previously locked student against fresh actor contacts and official returns."""
import numpy as np

from natural_sparse_student import CHOICES, METHODS, OUT, TARGET, TASK, TEST, digest, index, read
from feedback_data import save_json


def within_scene_auc(risk, contacts):
    positive, negative = risk[contacts], risk[~contacts]
    if len(positive)==0 or len(negative)==0:
        return np.nan
    gap=positive[:,None]-negative[None]
    return float(np.mean((gap>0) + .5*(gap==0)))


def paired_interval(values, groups):
    values=np.asarray(values,dtype=float)
    groups=np.asarray(groups)
    finite=np.isfinite(values)
    if not np.any(finite):
        return {"mean":None,"ci95":None,"scenes":0,"drives":0}
    values,groups=values[finite],groups[finite]
    strata=np.unique(groups)
    by_group=np.array([[values[groups==g].sum(),(groups==g).sum()] for g in strata])
    rng=np.random.default_rng(20261201)
    picks=rng.integers(0,len(strata),size=(5000,len(strata)))
    draw=by_group[picks].sum(axis=1)
    ci=np.quantile(draw[:,0]/draw[:,1],[.025,.975])
    return {"mean":float(np.mean(values)),"ci95":ci.tolist(),"scenes":len(values),"drives":len(strata)}


def run():
    lock=read(OUT/"choices-lock.json")
    assert lock["predictions_sha256"]==digest(OUT/"predictions.npz")
    pred=np.load(OUT/"predictions.npz")
    names=list(pred["names"])
    truth_path=TASK/"results/natural-observed-prior/student-targets.json"
    gold_doc=read(truth_path)
    assert gold_doc["action_order"]==names
    gold=index(truth_path)
    official_path=TEST/"mixed-menu/scored-rows.json"
    scored=read(official_path)
    assert scored["action_order"][:13]==[names[j] for j in CHOICES]
    official={r["token"]:r for r in scored["rows"]}
    ids=list(pred["ids"])
    assert set(gold)==set(ids)==set(official)
    assert all(gold[t]["session"]==g for t,g in zip(ids,pred["groups"]))
    y=np.array([gold[t]["contact"] for t in ids],dtype=bool)
    assert y.shape==(64,23)
    s=np.array([official[t]["scores_0_100"] for t in ids])
    pdms=s[:,:,scored["official_components"].index("score")]
    liability=s[:,:,scored["official_components"].index("no_at_fault_collisions")]<100
    row=np.arange(len(ids))
    lookup={j:i for i,j in enumerate(CHOICES)}
    def policy_data(selected):
        return {"pdms":pdms[row,selected],"any_at_fault":liability[row,selected].astype(float)}
    groups=pred["groups"]
    details={}
    raw={}
    for i,method in enumerate(METHODS):
        prob=pred["risk"][:,i,:]
        rr=policy_data(np.array([lookup[j] for j in pred["selected"][:,i]]))
        for label,ix in (("19",TARGET),("seven",np.arange(7)),("twelve",np.arange(11,23))):
            rr["within_scene_auc_"+label]=np.array([within_scene_auc(a[ix],b[ix]) for a,b in zip(prob,y)])
            rr["brier_"+label]=np.mean((prob[:,ix]-y[:,ix])**2,axis=1)
        raw[method]=rr
    rand=[raw[f"random_{j}"] for j in range(8)]
    raw["random_mean"]={k:np.mean([r[k] for r in rand],axis=0) for k in rand[0]}
    raw["original"]=policy_data(np.zeros(len(ids),dtype=int))
    raw["medoid"]=policy_data(np.array([official[t]["choices"]["medoid_with_p"] for t in ids]))
    report_methods=["four","four_plus_cert","exhaustive","random_mean","original","medoid"]
    for m in report_methods:
        details[m]={k:paired_interval(v,groups) for k,v in raw[m].items()}
        for other in ("four","random_mean","exhaustive","original"):
            if other!=m:
                for k,v in raw[m].items():
                    if k in raw[other]:
                        details[m][k+"_minus_"+other]=paired_interval(v-raw[other][k],groups)
    truth_counts={tag:{"slots":int(y[:,ix].size),"contacts":int(y[:,ix].sum()),
                       "scenes_with_both_labels":int(np.sum(y[:,ix].any(axis=1)&(~y[:,ix]).any(axis=1)))}
                  for tag,ix in (("19",TARGET),("seven",np.arange(7)),("twelve",np.arange(11,23)))}
    save_json(OUT/"summary.json",{"cases":len(ids),"drives":len(set(groups)),"methods":details,
              "truth":truth_counts,"input_receipts":{"prediction_lock_sha256":digest(OUT/"choices-lock.json"),
              "truth_sha256":digest(truth_path),"official_sha256":digest(official_path)},
              "primary":"four_plus_cert minus four: within_scene_auc_19; paired by held-out drive"})
    print(truth_counts,details["four_plus_cert"]["within_scene_auc_19_minus_four"],flush=True)


if __name__=="__main__":
    run()
