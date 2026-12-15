from pathlib import Path
import sys
T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T/"src/edge_evening"))
from dispatch import A,B,submit
E="src/edge_recovery/";R="runtime/edge-source-recovery/";ev=E+"eval_recovery.py";train=E+"train_recovery.py"
code=[train,ev,E+"source_program.py","src/edge_expert_distill/eval_expert.py","src/edge_expert_distill/train_expert.py","src/edge_evening/official.py","src/edge_evening/compact_eval.py"]
if __name__=="__main__":
    submit("recovery-16train",A,16,72,220,-17,[R+"captures/fit/complete.json",R+"smoke-trained/live-expert-recovery-271183/complete.json"],code,[train,"grid"])
    for s,node in (("design",A),("confirm",B),("TEST",A),("NAVHARD",B)):
        internal=s in ("design","confirm");dest=R+("evaluations" if internal else "official")+"/"+s+"/";tag=s.lower()
        submit("recovery-"+tag+"-pred",node,0,12,61,-29,[R+"trained/complete.json"]+([] if s=="design" else [R+"frozen-policy.json"]),code,[ev,"predict",s])
        vv=("navhard",) if s=="NAVHARD" else ("v1","v2")
        for v in vv:submit("recovery-"+tag+"-"+v,B if v=="v2" else A,0,36,158,-29 if s=="design" else -25,[dest+"exports.json"],code,[ev,"panel" if internal else "score",s,"--protocol",v])
        if s=="design" or not internal:submit("recovery-"+tag+"-accept",node,0,7,29,-31,[dest+v+"-verified.json" for v in vv],code,[ev,"choose" if internal else "stats",s])
        if internal:submit("recovery-"+tag+"-response",node,0,10,38,-28,[R+f"captures/{s}/complete.json",R+"frozen-policy.json"],code,[ev,"response",s])
