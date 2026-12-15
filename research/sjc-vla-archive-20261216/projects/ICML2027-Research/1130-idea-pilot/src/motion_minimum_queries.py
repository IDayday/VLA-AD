"""Exhaustive hindsight query-set lower bound for the actual five native VLA actions."""
from itertools import combinations
from pathlib import Path
import argparse
import numpy as np
from feedback_data import TASK,save_json
from motion_certificate_student import arrays
from motion_evidence import ci_factory
import motion_label_transport as geom
from motion_label_transport_extended import use_wide_grid
from motion_observed import read

OUT=TASK/"results/motion-minimum-queries"


def bits(mask):return int.from_bytes(np.packbits(mask,bitorder="little").tobytes(),"little")


def minimum(state,truth,probes,reps,dist,with_probes):
    # These binary measurements use the realized feedback to evaluate the best possible
    # ex-post subset. They never enter the acquisition policy or a student's predictions.
    targets=[(w,a) for a in sorted(set(reps[2:7])) for w in range(2)]
    paid_source={(w,a):probes[w,a] for a in (0,1) for w in (0,1)} if with_probes else {}
    known=[int(paid_source.get(p,0)) for p in targets]
    queried=[j for j,q in enumerate(known) if q==0]
    init=geom.initial_mask(state,probes) if with_probes else np.ones(state.shape[-1],bool)
    start=bits(init)
    keep=[bits(state[p]!=-truth[p]) for p in targets]
    bad=[bits(state[p]!=truth[p]) for p in targets]
    labels=[int(truth[p]) for p in targets]
    full_len=decision_len=None
    for size in range(len(queried)+1):
        for choice in combinations(queried,size):
            alive=start;ans=known.copy()
            for j in choice:alive &=keep[j];ans[j]=labels[j]
            if alive:
                for j in queried:
                    if not ans[j] and alive&bad[j]==0:ans[j]=labels[j]
            if full_len is None and all(ans):full_len=size
            if decision_len is None:
                can_decide=[]
                for w in (0,1):
                    local=[(dist[a],ans[j]) for j,(world,a) in enumerate(targets) if world==w]
                    upp=np.array([v if z!=geom.HIT else 0. for v,z in local])
                    low=np.array([v if z==geom.SAFE else 0. for v,z in local])
                    can_decide.append(any(np.max(np.delete(upp,j),initial=0.)-lo<1e-8 for j,lo in enumerate(low)))
                if all(can_decide):decision_len=size
            if full_len is not None and decision_len is not None:return full_len,decision_len
    raise ValueError("Querying every unique candidate did not resolve its return")


def run(panel):
    root=TASK/"results/motion-label-transport"
    if panel!="primary":root=root/panel;use_wide_grid()
    b=arrays(root/"blind-features.npz");y=arrays(root/"verified-contacts.npz")["actual"]
    q=read(root/"query-traces.json")["rows"];rows=[]
    for i,paths in enumerate(b["paths"]):
        if q[i]["id"]!=b["id"][i]:raise ValueError("Query record order changed")
        st=geom.geometry_states(paths[:7],b["speeds"][i]);reps=geom.representatives(paths[:7])
        d=np.linalg.norm(np.diff(paths[:7,:,:2],axis=1),axis=2).sum(1)
        with4,win=minimum(st,y[i],b["probes"][i],reps,d,True)
        cold,cwin=minimum(st,y[i],b["probes"][i],reps,d,False)
        actual=q[i]["native_vla"]["maximum_split"]["budgets"]["4"]["including_probe_calls"]
        if actual+1e-7<with4+4:raise ValueError("Adaptive procedure beat full certificate minimum")
        rows.append({"id":b["id"][i],"group":b["group"][i],"hindsight_complete_after_four":with4+4,
                     "adaptive_complete_after_four":actual,"excess_queries":actual-with4-4,
                     "hindsight_decision_after_four":win+4,"hindsight_complete_cold":cold,"hindsight_decision_cold":cwin})
    ci=ci_factory([r["group"] for r in rows])
    save_json(OUT/(panel+".json"),{"cases":len(rows),"groups":len(set(b["group"])),
                 "metrics":{k:ci([r[k] for r in rows]) for k in list(rows[0])[2:]},"rows":rows})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("panel",choices=("primary","blind54","crossing"));run(p.parse_args().panel)
