"""Separate learned routing from the already-strong fixed trajectories on source held-out data."""

import argparse

import numpy as np
import torch

from choice import frozen_choices
from opportunity import bootstrap, safety_events, verified
from source_panel import ROOT, ROLES, bind, once, read


FOCUS=("learned-idm","learned-logged","learned-logged-at-idm-gate")
CONTROLS=("drivor-mean","six-components","main","soft-S","learned-logged","learned-logged-at-idm-gate")


def analyze(role):
    design=ROOT/"design.json"
    proof=read(design)
    if proof["status"]!="SOURCE_B_FROZEN_FOR_C_AND_OFFICIAL":
        raise ValueError("The deployment must first be selected on the frozen B population")
    if role=="C" and read(ROOT/"confirm.json")["design"]!=bind(design):
        raise ValueError("Demand independent source C confirmation for the same policy")
    z=verified(role,0,ROLES[role][1])
    select=frozen_choices(z["context"],z["poses"],proof)
    rows=np.arange(len(z["tokens"]))
    severe=safety_events(z["idm_metrics"],z["metric_names"]).any(-1)
    statistic=bootstrap(z["sessions"])
    outcome={}
    for target in FOCUS:
        for reference in CONTROLS:
            if reference==target:
                continue
            a,b = select[target], select[reference]
            old,new=severe[rows,b],severe[rows,a]
            changed=np.any(z["poses"][rows,a]!=z["poses"][rows,b],axis=(1,2))
            comparisons={metric:statistic(z[metric][rows,a]-z[metric][rows,b])
                         for metric in ("idm","log_v2","log_v1")}
            outcome[target+" minus "+reference]={"physical_plan_changed":int(changed.sum()),
                                                  "new_severe_count":int((new&~old).sum()),
                                                  "avoided_severe_count":int((old&~new).sum()),**comparisons}
    return {"role":role,"rows":len(rows),"recordings":len(np.unique(z["sessions"])),"comparisons":outcome}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.parse_args()
    torch.set_num_threads(1)
    once(ROOT/"source-contrasts.json",{"status":"SAME_CAPACITY_AND_STATIC_PAIRED_SOURCE_CONTRASTS",
                                       "design":bind(ROOT/"design.json"),"results":{role:analyze(role) for role in ("B","C")}})
