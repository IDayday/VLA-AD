"""Expose the held-out nearest-teacher control requested during paper review."""
import numpy as np
from support_factorial import recording_bootstrap
from own_support import COPIES,ROOT,path,read,sha,tokens_for,write
from support_eval import cohort

if __name__=="__main__":
    parent=cohort("confirm","main");summary=read(parent/"summary.json");cmd=read(parent/"commands.json")
    ts=tokens_for("confirm");stat,n=recording_bootstrap(ts)
    if n!=23 or len(ts)!=1536 or cmd["sha256"]!=sha(parent/"commands.npz"):raise ValueError("Wrong previously frozen confirmation roster")
    output={}
    for v,field in (("v1","score"),("v2","score_no_ec")):
        folder=parent/v;rec=read(folder/"complete.json");ids=np.load(folder/"candidate_ids.npy")[0].tolist()
        if (rec["input_sha256"]!=cmd["sha256"] or summary["native_sha256"][v]!=sha(folder/"complete.json") or sha(folder/"metrics.npy")!=rec["files_sha256"]["metrics.npy"]
                or not np.array_equal(np.load(folder/"tokens.npy").astype(str),ts)):raise ValueError("Changed native matched scores")
        values=100*np.load(folder/"metrics.npy")[:,:,rec["metric_names"].index(field)].astype(np.float64);result={}
        for b in ("release","sft-g2"):
            scores={arm:np.stack([values[:,ids.index(f"{bone}.{seed}.{arm}")] for bone,seed in COPIES if bone==b])
               for arm in ("native-teacher","nearest-teacher","native-student")}
            result[b]={"scores":{k:float(z.mean()) for k,z in scores.items()},
                       "nearest_minus_slot":stat((scores["nearest-teacher"]-scores["native-teacher"]).mean(0)),
                       "student_minus_nearest":stat((scores["native-student"]-scores["nearest-teacher"]).mean(0))}
        output[v]=result
    dst=ROOT/"factorial/nearest-heldout.json";write(dst,{"role":"held-out new scoring heads on reused confirmation drives","rows":len(ts),"recordings":n,
         "protocols":output,"from_native_executions":summary["native_sha256"]})
    print({v:{b:round(x["student_minus_nearest"]["mean_pp"],3) for b,x in q.items()} for v,q in output.items()})
