"""No best epoch selection. Evaluate epoch 0,1,...,20 with identical log resampling."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import eval28 as ev

sys.path.insert(0,str(ev.ROOT/"noisemap20-selector"))
from replay import ci_fn
EPOCHS = list(range(21))


def reduce_curve(x):
    ev.check(x.shape[0]==21 and x.ndim==2,"incomplete epoch curve")
    return dict(initial=x[0],final=x[-1],late=x[16:].mean(0),
                auc=(x[1:]+x[:-1]).mean(0)*.5,
                first_half=(x[1:11]+x[:10]).mean(0)*.5,
                second_half=(x[11:]+x[10:-1]).mean(0)*.5)


def collect(folder,ids,ci):
    series,info,stats = [],[],{}
    for e in EPOCHS:
        data = ev.read(folder/f"epoch{e:02}"/"scores.npz")
        np.testing.assert_array_equal(ids,data["row"])
        m,raw,pi,q = ev.measure(data)
        if e==1:
            per_epoch = m["step"]
            ev.check(per_epoch>0,"empty epoch")
        ev.check(m["epoch"]==e and m["step"]==(e*per_epoch if e else 0),"schedule")
        ev.check(not e or (m["arm"]==info[0]["arm"] and m["panel"]==info[0]["panel"]),"panel")
        if not e:
            good = data["y"][:,:,0,0]>=.9
        raw["lost90"] = (good & (data["y"][:,:,0,0]<.9)).mean(1)
        raw["added90"] = (~good & (data["y"][:,:,0,0]>=.9)).mean(1)
        stats[str(e)] = ci(raw)
        series.append(raw)
        info.append(m)
    flat = {}
    for name in sorted(set.intersection(*(set(row) for row in series))):
        for metric,d in reduce_curve(np.stack([row[name] for row in series])).items():
            flat[name+"_"+metric] = d
    return info,stats,flat


def report(root,base):
    meta = json.loads(ev.read(root/"epoch00"/"scores.npz")["meta"].item())
    ids = ev.panel(meta["panel"])
    ci = ci_fn(ev.design("group")[ids])
    info,points,flat = collect(root,ids,ci)
    ref,_,old = collect(base,ids,ci)
    ev.check([m["step"] for m in info]==[m["step"] for m in ref],"unmatched budgets")
    np.testing.assert_allclose(flat["S_initial"],old["S_initial"],atol=1.e-5,rtol=0)
    out = dict(arm=info[0]["arm"],baseline=ref[0]["arm"],panel=meta["panel"],
               steps=[m["step"] for m in info],checkpoints=[m["checkpoint"] for m in info],
               refs=[m["checkpoint"] for m in ref],points=points,levels=ci(flat),
               paired=ci({k:flat[k]-old[k] for k in flat.keys() & old.keys()}),
               notes="J and forced only aggregated if available every epoch. Paired 95% log intervals. "
                     "late averages epochs 16-20 inclusive. auc uses trapezoids from initialization. "
                     "lost90 and added90 are unconditional fractions of all matched draws.")
    with (root/("curve-vs-"+ref[0]["arm"]+".json")).open("x") as f:
        json.dump(out,f,indent=1,sort_keys=True,allow_nan=False)
        f.write("\n")
    print({k:out["paired"][k] for k in ("S_final","S_late","S_auc","F_late")})


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--base",type=Path,required=True)
    a = parser.parse_args()
    report(a.root,a.base)
