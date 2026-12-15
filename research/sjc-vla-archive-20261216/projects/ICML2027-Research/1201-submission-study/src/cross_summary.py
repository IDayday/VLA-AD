"""Measure action choice, actionable headroom and shared query savings on two VLA families."""
from collections import Counter
import numpy as np
from hug_audit import boot
from hug_board import DIRECTORY,select
from cross_acquire import BUDGETS,LOCK,OUT
from study_common import digest,load,save


def mean_interval(values,rows,unit="recording"):
    x=np.asarray(values,float)
    rng=np.random.default_rng(12012026)
    num=np.zeros(20000);den=np.zeros(20000)
    for ds in sorted({r["dataset"] for r in rows}):
        use=[i for i,r in enumerate(rows) if r["dataset"]==ds]
        groups,iv=np.unique([rows[i][unit] for i in use],return_inverse=True)
        s=np.bincount(iv,weights=x[use]);n=np.bincount(iv)
        take=rng.integers(0,len(groups),(len(num),len(groups)))
        num+=s[take].sum(axis=1);den+=n[take].sum(axis=1)
    return {"mean":float(x.mean()),"ci95":np.quantile(num/den,[.025,.975]).tolist(),"independent_unit":unit}


def main():
    lock=load(LOCK);rows=select("confirmation")
    metadata=load(DIRECTORY/"recording-classes.json")["rows"]
    for r in rows:r["recording"]=metadata[r["id"]]["recording"]
    data=[load(OUT/"replay"/"confirmation"/(r["id"]+".json")) for r in rows]
    if len(data)!=57 or len(set(v["id"] for v in data))!=57:raise ValueError("Incomplete confirmation menus")
    costs={}
    risk=np.asarray([v["risk_per_slot"] for v in data])
    if risk.shape!=(len(rows),10):raise ValueError("Full two-family menu must have ten original plans")
    for family,key in lock["best"].items():costs[family]=[v["decision"][key]["count"] for v in data]
    saving={unit:boot(costs["joint"],costs["local"],rows,unit) for unit in ("group","recording")}
    lazy_saving={u:boot([v["decision"]["joint/lazy"]["count"] for v in data],
                         [v["decision"]["local/lazy"]["count"] for v in data],rows,u) for u in ("group","recording")}
    best=risk.min(axis=1)
    i=np.arange(len(rows))
    selection={"original_qwen_slot_0":np.zeros(len(rows),int),"alpa_slot_0":np.full(len(rows),8),
               "development_best_fixed":np.full(len(rows),lock["fixed_slot"]),"progress_only":np.asarray([np.argmax(v["progress_per_slot"]) for v in data]),
               "oracle":np.asarray([v["winner"] for v in data])}
    for family,key in lock["best"].items():
        for b in BUDGETS:
            selection[f"{family}_budget_{b}"]=np.asarray([v["first"][v["decision"][key]["anytime"][str(b)]["selected"]] for v in data])
    decision_risk={};ref=risk[:,lock["fixed_slot"]]
    for key,idx in selection.items():
        rr=risk[i,idx]
        decision_risk[key]={"mean_failure_worlds":float(rr.mean()),
            "risk_improvement_vs_fixed":mean_interval((ref-rr)/6,rows),"risk_regret":mean_interval((rr-best)/6,rows),
            "risk_optimal":int((rr==best).sum()),"families_selected":{"qwen":int((idx<8).sum()),"alpamayo":int((idx>=8).sum())}}
    live_rows=[];live_joint=[];live_local=[]
    for r,v in zip(rows,data):
        if r["id"] not in lock["live"]:continue
        receipt=load(OUT/"actual"/(r["id"]+".json"))
        times={}
        for fam,k in lock["best"].items():
            act=receipt["methods"][fam];offline=v["decision"][k]
            if act["events"]!=offline["events"] or act["winner"]!=offline["winner"]:
                raise ValueError("Physical callbacks and offline decisions disagree")
            times[fam]=act["wall_s"]+receipt["public_preparation_s"]
        live_rows.append(r);live_joint.append(times["joint"]);live_local.append(times["local"])
    if len(live_rows)!=len(lock["live"]):raise ValueError("Missing independent native timing run")
    rescued=np.asarray([v["worlds_rescued_by_new_family"] for v in data])
    result={"roads":len(rows),"recordings":len({r["recording"] for r in rows}),"native_labels_before_alias":len(rows)*60,
            "method_lock_sha256":digest(LOCK),"policies":lock["best"],"fixed_slot":lock["fixed_slot"],
            "cross_family_worlds_rescued":int(rescued.sum()),"roads_with_rescue":int((rescued>0).sum()),
            "rescue_fraction_by_recording":mean_interval((rescued>0).astype(int),rows),
            "risk_varies_within_qwen":int(np.count_nonzero(np.ptp(risk[:,:8],axis=1))),
            "risk_varies_within_full_menu":int(np.count_nonzero(np.ptp(risk,axis=1))),
            "decision_query_savings":saving,"lazy_vs_lazy":lazy_saving,"query_totals":{k:sum(v) for k,v in costs.items()},
            "actual_operating_savings":{u:boot(live_joint,live_local,live_rows,u) for u in ("group","recording")},
            "decision_risk":decision_risk}
    save(OUT/"summary.json",result)
    print(result["roads"],result["roads_with_rescue"],result["query_totals"],flush=True)


if __name__=="__main__":main()
