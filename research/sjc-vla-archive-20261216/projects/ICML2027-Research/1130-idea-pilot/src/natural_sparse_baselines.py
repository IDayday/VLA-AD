"""Post-hoc outcome-free ranking controls for the fixed 64-scene student audit."""
import numpy as np

from natural_sparse_student import OUT, TARGET, TASK, TEST, index, read
from natural_sparse_student_eval import paired_interval, within_scene_auc
from feedback_data import save_json


def run():
    benchmark=read(OUT/"summary.json")
    gold=index(TASK/"results/natural-observed-prior/student-targets.json")
    pred=np.load(OUT/"predictions.npz")
    ids=pred["ids"]
    scores={"distance_from_original":[],"length":[],"forward_endpoint":[],"tie":[]}
    fitted=[]
    for i,t in enumerate(ids):
        original=read(TEST/"choices"/(t+".json"))["actions"]
        mixed=read(TEST/"mixed-menu/candidates"/(t+".json"))["actions"]
        xy=np.asarray([r["submitted_trajectory"] for r in original+mixed])[:,:,:2]
        y=np.asarray(gold[t]["contact"],dtype=bool)[TARGET]
        raw={"distance_from_original":np.linalg.norm(xy-xy[0],axis=2).mean(axis=1),"length":pred["arc"][i],
             "forward_endpoint":xy[:,-1,0],"tie":np.zeros(len(xy))}
        for k,v in raw.items():
            scores[k].append(within_scene_auc(v[TARGET],y))
        method=list(pred["methods"]).index("four_plus_cert")
        fitted.append(within_scene_auc(pred["risk"][i,method,TARGET],y))
    entries={k:{"within_scene_auc":paired_interval(v,pred["groups"]),
                "student_minus_baseline":paired_interval(np.asarray(fitted)-v,pred["groups"])} for k,v in scores.items()}
    assert abs(np.nanmean(fitted)-benchmark["methods"]["four_plus_cert"]["within_scene_auc_19"]["mean"])<1e-12
    save_json(OUT/"posthoc-geometry-baselines.json",{"scope":"After the locked student test, no fitting or target scoring",
              "risk_direction":"larger value means greater preselected actor-contact risk","methods":entries})
    print({k:v["within_scene_auc"]["mean"] for k,v in entries.items()})


if __name__=="__main__":
    run()
