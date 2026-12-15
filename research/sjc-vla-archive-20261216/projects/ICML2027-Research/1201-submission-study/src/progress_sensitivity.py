"""Compare native counterfactual decisions when public forward progress is constrained."""
from collections import Counter
import numpy as np
from acquisition_api import build_model
from acquisition_lazy_decision import identify as lazy
from cross_acquire import OUT,labels,packet
from cross_summary import mean_interval
from decision_policy import answer,local_model,priority_from_progress
from hug_audit import boot
from hug_board import DIRECTORY,select
from hug_geometry import geometry_states
from study_common import TASK,digest,load,save


def main():
    dev=select("development");test=select("confirmation")
    recmap=load(DIRECTORY/"recording-classes.json")["rows"]
    for r in test:r["recording"]=recmap[r["id"]]["recording"]
    training=[labels(r) for r in dev]
    prior_risk=np.stack([arr.sum(axis=0) for arr in training]).mean(axis=0)
    dev_progress=np.stack([np.maximum(0,load(OUT/"replay/development"/(r["id"]+".json"))["progress_per_slot"]) for r in dev]).mean(axis=0)
    order=np.lexsort((np.arange(10),-dev_progress,prior_risk))
    floors=(0.,.6,.8,.9)
    per={str(x):[] for x in floors}
    for r in test:
        _,d=packet(r);first=d["canonical"]
        forward=np.maximum(d["local"][:,-1,0],0.)
        fastest=int(np.argmax(forward));truth=labels(r);yfull=truth[:,first]
        for floor in floors:
            keep=np.flatnonzero(forward>=floor*forward[fastest]-1e-10)
            indices=first[keep]
            risk=yfull[:,keep].sum(axis=0)
            pr=priority_from_progress(forward[keep])
            win=answer(yfull[:,keep],pr)
            fixed=next(a for a in order if d["alias"][a] in keep)
            slowest=int(np.argmin(forward[keep]))
            row={"id":r["id"],"eligible_unique":len(keep),"both_families":bool(np.any(indices<8) and np.any(indices>=8)),
                 "fastest":int(first[fastest]),"winner":int(indices[win]),"slowest":int(indices[slowest]),"fixed":int(fixed),
                 "risk_fastest":int(yfull[:,fastest].sum()),"risk_winner":int(risk[win]),"risk_slowest":int(risk[slowest]),
                 "risk_dev_fixed":int(truth[:,fixed].sum()),"forward_fastest":float(forward[fastest]),
                 "forward_winner":float(forward[keep][win]),"forward_slowest":float(forward[keep][slowest]),
                 "forward_dev_fixed":float(forward[d['alias'][fixed]]),"risk_varies":bool(np.ptp(risk))}
            if floor==.8:
                states=geometry_states(d["local"][keep],d["travel"])
                model=build_model(states,eligible=d["eligible"][keep],historical_tables=np.stack([t[:,indices] for t in training]))
                for family,m in (("local",local_model(model)),("joint",model)):
                    res=lazy(m,pr,lambda w,a:int(yfull[w,keep[a]]))
                    if res["winner"]!=win:raise ValueError("Progress-conditioned winner incorrect")
                    row[family+"_q"]=res["n_queries"]
            per[str(floor)].append(row)
    analysis={}
    for floor in floors:
        rows=per[str(floor)]
        result={"eligible_actions":sum(x["eligible_unique"] for x in rows),"roads_with_two_families":sum(x["both_families"] for x in rows),
                "roads_with_risk_difference":sum(x["risk_varies"] for x in rows),
                "roads_with_safety_gain_over_fastest":sum(x["risk_winner"]<x["risk_fastest"] for x in rows)}
        for k in ("fastest","winner","slowest","dev_fixed"):
            result[k]={"mean_failure_rate":mean_interval([v["risk_"+k]/6 for v in rows],test),
                       "mean_planned_forward_m":mean_interval([v["forward_"+k] for v in rows],test),
                       "risk_gap_to_oracle":mean_interval([(v["risk_"+k]-v["risk_winner"])/6 for v in rows],test)}
        result["progress_paid_for_best_risk_m"]=mean_interval([v["forward_fastest"]-v["forward_winner"] for v in rows],test)
        if floor==.8:
            result["lazy_queries"]={k:sum(r[k+"_q"] for r in rows) for k in ("joint","local")}
            result["lazy_saving"]=boot([v["joint_q"] for v in rows],[v["local_q"] for v in rows],test,"recording")
        analysis[str(floor)]=result
    dest=OUT/"progress-sensitivity.json"
    save(dest,{"floors":analysis,"cases":per,"training_order":order.tolist(),
         "contract_sha256":digest(TASK/"notes/progress-sensitivity.md"),"code_sha256":digest(__file__)})
    print(dest,flush=True)


if __name__=="__main__":main()
