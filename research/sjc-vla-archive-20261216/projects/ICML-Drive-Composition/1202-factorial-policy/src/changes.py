from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]/"results"
outputs={}
for ver in (1,2):
    root=ROOT/f"projection/clock-v{ver}-test"
    def read(k):return pd.read_csv(root/(k+".csv.gz"),dtype={"token":str}).set_index("token").sort_index()
    by={k:read(k) for k in ("aa","bb","anchored","free_clock","retime","posavg","low")}
    tables={}
    for name in ("anchored","low","retime"):
        donor=by[name]
        base=by["bb"]
        diff=donor.score-base.score
        gates=["no_at_fault_collisions","drivable_area_compliance"]+([] if ver==1 else ["driving_direction_compliance","traffic_light_compliance"])
        bad1=base[gates].prod(axis=1)==0;bad2=donor[gates].prod(axis=1)==0
        group={}
        for key,mask in (("rescued",bad1&~bad2),("new_zero",~bad1&bad2),("both_nonzero",~bad1&~bad2),("both_zero",bad1&bad2)):
            group[key]={"n":int(mask.sum()),"contribution_pp":float(diff[mask].sum()/len(diff)*100)}
        tables[name]=dict(n_pos=int((diff>.00001).sum()),n_neg=int((diff<-.00001).sum()),n_big_wins=int((diff>.1).sum()),n_big_losses=int((diff<-.1).sum()),
             noncollision_prevented=int(((donor.no_at_fault_collisions==1)&(base.no_at_fault_collisions<1)).sum()),
             new_at_fault=int(((donor.no_at_fault_collisions<1)&(base.no_at_fault_collisions==1)).sum()),
             dac_changes=int((donor.drivable_area_compliance!=base.drivable_area_compliance).sum()),transitions=group)
    outputs["v"+str(ver)]=tables
(ROOT/"clock-transition-audit.json").write_text(json.dumps(outputs,indent=2));print(json.dumps({k:v["anchored"] for k,v in outputs.items()}))
