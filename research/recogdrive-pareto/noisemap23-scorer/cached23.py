"""Compare frozen selectors on the 2cf6a9b cache. Needs neither new generation nor simulation."""
from pathlib import Path
import argparse
import json
from eval23 import opportunity
import os

import numpy as np
import torch
from eval23 import Decision,Frames,base,rebuild,audit,cache,check,save,HERE


def compare(data,refs,models,frames,rows,batch):
    x,p,pi,routes,y,g,_ = data
    n = len(rows)
    shift = audit.swapped(g)
    i = np.arange(n)
    locked = [(u,z,p[i[:,None],u,z]) for u,z in (
        cache.slots(pi,routes["D0"],16,"equal",r) for r in range(cache.REPS))]
    # Original heads use their own features. Do not inject these priors into Q.
    expected = json.loads((HERE.parent/"noisemap21-direct-results/cache.json").read_bytes())
    one = audit.scores(refs,x,None,None)
    frozen = [audit.scores(refs,x,None,None,plans,z) for _,z,plans in locked]
    for name,(router,head) in models.items():
        tmp = {}
        v = []
        for start in range(0,n,batch):
            ids = i[start:start+batch]
            t,s = [torch.stack(a) for a in zip(*(frames(row) for row in rows[ids]))]
            v.append(router.bind(t,s).v.cpu().numpy())
            head.bind(t,s)
            for r,(_,z,plans) in enumerate(locked):
                for k,scores in head.options(plans[ids],z[ids]).items():
                    label = name if k==head.rule+"_0.0" else name+"."+k
                    tmp.setdefault((r,label),[]).append(scores)
            other = torch.stack([frames(j)[0] for j in rows[shift[ids]]])
            vbad = router.bind(other,s).v.cpu().numpy()
            tmp.setdefault((-1,"swap"),[]).append(vbad)
            head.bind(other,s)
            for r,(_,z,plans) in enumerate(locked):
                vbad = head.options(plans[ids],z[ids])[head.rule+"_0.0"]
                tmp.setdefault((r,name+".swap"),[]).append(vbad)
        one[name] = np.concatenate(v)
        one[name+".swap"] = np.concatenate(tmp.pop((-1,"swap")))
        for (r,label),values in tmp.items():
            frozen[r][label] = np.concatenate(values)
    a = audit.one(one,y)
    d = []
    for pred,(u,z,_) in zip(frozen,locked):
        labels = y[i[:,None],u,z]
        detail = audit.pool(pred,labels,z)
        for name,v in opportunity(pred,labels,z).items():
            detail[name].update(v)
        d.append(detail)
    avg = {m:{k:np.mean([v[m][k] for v in d],0) for k in d[0][m]} for m in d[0]}
    ci = cache.ci_fn(g)
    out = {}
    primary = next(iter(models))
    for k,record in (("one",a),("pool16",avg)):
        levels = {name:ci(r) for name,r in record.items()}
        for arm in rebuild.op.ARMS:
            for t,ref in expected[k]["levels"][arm].items():
                np.testing.assert_allclose(levels["old_"+arm][t],ref,atol=2e-5,rtol=0)
        diff = {m:cache.deltas(ci,record[primary],r) for m,r in record.items() if m!=primary}
        out[k] = dict(levels=levels,primary_minus=diff)
    out["pool16"]["capture"] = audit.ratios(avg,g)
    out["primary"] = primary
    out["locked_weights"] = {m:[h.signature for h in pair] for m,pair in models.items()}
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--other",action="append",type=Path,default=[])
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--output",type=Path)
    a = parser.parse_args()
    root,p1,z = map(lambda k:Path(os.environ[k]),("NEW","P1","Z"))
    features = Frames(os.environ["FEATURE_LOCAL"],os.environ["NAV8"])
    with np.load(root/"pool/D0/scored.npz",allow_pickle=False) as f:
        rows = f["row"][128:]
    data = cache.load_panel(root,p1,None)
    features.verify(rows,data[0])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    legacy = {"old_"+k:rebuild.op.Planner(z/"main/models/top1",k) for k in rebuild.op.ARMS}
    paths = [a.run,*a.other]
    models = {path.name:(Decision(path,1,dev),Decision(path,16,dev)) for path in paths}
    check(len(models)==len(paths) and not set(legacy)&set(models),"arm names")
    result = compare(data,legacy,models,features,rows,a.batch)
    save(a.output or a.run/"cache.json",result)
    print({k:v["levels"][a.run.name]["S"] for k,v in result.items() if k in ("one","pool16")})
