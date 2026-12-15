"""Post-freeze readout of held-reconstruction predictions along both supervision axes."""

from pathlib import Path
import sys

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from motion_factor_data import OUT,load,read,subset,write
from motion_factor_model import predict


def panel():
    output={}
    for menu in ("native","fixed"):
        endpoints=load("endpoints",set(range(5)),menu)
        parents=endpoints["parent"]
        entire=load("constant",set(range(5)),menu)
        where={cid:i for i,cid in enumerate(entire["id"])}
        constant=subset(entire,np.asarray([where[p] for p in parents]))
        # Cross-process labels are identical; each has separately observed RGB history.
        assert np.array_equal(constant["scores"],endpoints["scores"])
        old={}
        for f in sorted(set(endpoints["fold"])):
            test=subset(constant,constant["fold"]==f)
            fit=f if f in (0,1,2) else 4
            models=joblib.load(OUT/f"{menu}-fit-excluding-{fit}.joblib")
            score=predict(models,test)
            for key,val in score.items():
                if key not in old:old[key]=np.zeros((len(parents),2))
                old[key][constant["fold"]==f]=val
        all_profiles={"constant":old}
        for profile in ("endpoints","late"):
            with np.load(OUT/f"{menu}-{profile}-predictions.npz") as file:
                lookup={p:i for i,p in enumerate(file["parent"])}
                take=[lookup[p] for p in parents]
                assert np.array_equal(file["scores"][take],constant["scores"])
                all_profiles[profile]={k[4:]:file[k][take] for k in file.files if k.startswith("adv_")}
        groups,inv=np.unique(constant["group"],return_inverse=True);n=len(groups)
        weights=np.random.default_rng(59319).multinomial(n,np.full(n,1/n),size=5000);size=np.bincount(inv)
        def ci(a):
            b=(weights@np.bincount(inv,weights=a))/(weights@size)
            return [float(np.mean(a)),*np.quantile(b,[.025,.975]).tolist()]
        actual=(constant["scores"][:,:,1]-constant["scores"][:,:,0])
        target_contrast=actual[:,1]-actual[:,0]
        metrics={}
        for key in ("fusion_paired","fusion_point","fusion_shuffled","static_tree","rgb_tree","rgb_paired",
                    "qwen_paired","speed_paired","speed_point"):
            scores={p:d[key]*100 for p,d in all_profiles.items()}
            rows={}
            for p in ("constant","endpoints","late"):
                rows["opposite_future_contrast_error_"+p]=np.abs(scores[p][:,1]-scores[p][:,0]-target_contrast)
            for p,q in (("constant","endpoints"),("endpoints","late"),("constant","late")):
                rows["same_future_value_disagreement_"+p+"_"+q]=np.abs(scores[p]-scores[q]).mean(1)
                rows["same_future_action_disagreement_"+p+"_"+q]=np.mean((scores[p]>0)!=(scores[q]>0),axis=1)
            metrics[key]=rows
        output[menu]={k:{name:ci(values) for name,values in v.items()} for k,v in metrics.items()}
        output[menu]["paired_minus_point"]={k:ci(v-metrics["fusion_point"][k]) for k,v in metrics["fusion_paired"].items()}
    write(OUT/"axis-generalization-audit.json",{"status":"additional descriptive readout of already frozen models",
          "parents_per_menu":73,"units":"pp for value differences, fraction for action disagreements","menus":output})


if __name__=="__main__":
    with threadpool_limits(1):panel()
