"""Recover complete NavHard accounting without interpreting an undefined LQR result as an action."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import multiprocessing as mp
from time import monotonic
import numpy as np
from credit_inertia_agentinput import tracker_state,OVERLAP_STEPS
from dec04_action_certificate import DATA,DEST,BETAS,start_worker
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from total_request_certificate import check_or_abstain


def one(i):
    tr=DATA["tracker"];local=DATA["states"][i];ids=DATA["ids"][i];q=DATA["scores"][i]
    answer=check_or_abstain(tr,local,ids,q,BETAS)
    base=int(ids[q.argmax()])
    full=None
    for b in BETAS:
        rec=answer[str(b)];w=rec["witness"]
        if w is None:continue
        if full is None:full=tr.run(tracker_state(local[-1]),tr.vocabulary[ids])
        prev=tr.run(tracker_state(local[-2],prior=True),tr.vocabulary[[w["previous_id"]]])
        bits=tr.comfort_matrix(prev,full,OVERLAP_STEPS)[0]
        dense=int(ids[(q.astype(float)+b*np.log(.01+.99*bits)).argmax()])
        if dense!=w["action"] or dense==base:raise ValueError("Invalid physical witness")
    return {"token":str(DATA["tokens"][i]),"base":base,"result":answer}


def main(workers,fixture):
    source=ROOT/"cache/agentinput-inertia-v1/NAVHARD"
    menu=source/"current/menu.npz";states=source/"observation/observed.npz"
    if sha(menu)!=read(menu.parent/"PASS.json")["menu_sha256"] or sha(states)!=read(states.parent/"PASS.json")["source_sha256"]:
        raise ValueError("Changed observations")
    with np.load(menu) as z,np.load(states) as o:
        DATA.update(tokens=z["token"],scores=z["base"],ids=z["ids"],states=o["local"])
        np.testing.assert_array_equal(DATA["tokens"],o["token"])
    order=np.arange(2 if fixture else len(DATA["tokens"]))
    if len(DATA["tokens"])!=5912:raise ValueError("Incomplete target population")
    t=monotonic()
    if workers==1:
        start_worker();rows=[one(i) for i in order]
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork"),initializer=start_worker) as pool:
            rows=list(pool.map(one,order,chunksize=1))
    counts={}
    for b in BETAS:
        key=str(b);recs=[r["result"][key] for r in rows]
        counts[key]={"certified":sum(r["certified"] for r in recs),"unresolved":sum("unresolved" in r for r in recs),
                     "witnessed":sum(r["witness"] is not None for r in recs),"margin":sum(r["margin"] for r in recs)}
        if sum(counts[key][k] for k in ("certified","unresolved","witnessed"))!=len(rows):
            raise ValueError("Wrong classification support")
        if b in (.01,.04):
            arm="online-constrained" if b==.01 else "online-metric-first"
            with np.load(ROOT/"runs/metric-first-history-v1/NAVHARD"/(arm+".npz")) as z:
                known=dict(zip(z["token"].tolist(),z["action_id"].tolist()))
            if any(r["result"][key]["certified"] and r["base"]!=known[r["token"]] for r in rows):
                raise ValueError("Certified action differs from actual observed stream")
    dest=DEST/("hard-numerical-fixture.json" if fixture else "hard-full-safe.json")
    atomic_json(dest,{"status":"PASS","rows":len(rows),"population":"NAVHARD","wall_s":monotonic()-t,"workers":workers,
                      "threshold_counts":counts,"records":rows,"source":sha(menu),"implementation":sha(ROOT/"src/total_request_certificate.py")})
    print(len(rows),counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=1);p.add_argument("--fixture",action="store_true")
    a=p.parse_args();main(a.workers,a.fixture)
