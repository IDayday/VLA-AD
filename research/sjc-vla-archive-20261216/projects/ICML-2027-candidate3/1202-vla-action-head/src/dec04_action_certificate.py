"""Audit the full-vocabulary certificate on registered samples of actual VLA emissions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing as mp
from pathlib import Path
from time import monotonic
import numpy as np

from credit_inertia import Tracker
from credit_inertia_agentinput import OVERLAP_STEPS,tracker_state
from pack_labels import atomic_json
from request_action_invariance import check
from residual_panel import ROOT,read,sha

DEST=ROOT/"evidence/resume-1204/request-certificate"
BETAS=(.005,.01,.04)
DATA={}


def start_worker():
    DATA["tracker"]=Tracker()


def sample(i):
    tr=DATA["tracker"];local=DATA["states"][i];ids=DATA["ids"][i];q=DATA["scores"][i]
    start=monotonic()
    result=check(tr,local,ids,q,BETAS)
    base=int(ids[np.argmax(q)])
    if DATA["verify_witness"]:
        full=tr.run(tracker_state(local[-1]),tr.vocabulary[ids])
        for b in BETAS:
            rec=result[str(b)];w=rec["witness"]
            if w is None:continue
            prev=tr.run(tracker_state(local[-2],prior=True),tr.vocabulary[[w["previous_id"]]])
            bits=tr.comfort_matrix(prev,full,OVERLAP_STEPS)[0]
            actual=int(ids[(q.astype(float)+b*np.log(.01+.99*bits)).argmax()])
            if actual==base or actual!=w["action"]:
                raise ValueError("Positive ambiguity witness fails dense official reranking")
    return {"token":str(DATA["tokens"][i]),"base":base,"elapsed_s":monotonic()-start,"results":result}


def main(a):
    panel={"fixture":"TUNE-dev","dev64":"TUNE-dev","test256":"TEST","test-full":"TEST","hard-full":"NAVHARD"}[a.scope]
    source=ROOT/"cache/agentinput-inertia-v1"/panel
    menu=source/"current/menu.npz";states=source/"observation/observed.npz"
    if sha(menu)!=read(menu.parent/"PASS.json")["menu_sha256"] or sha(states)!=read(states.parent/"PASS.json")["source_sha256"]:
        raise ValueError("The raw observation or head emission has changed")
    with np.load(menu) as z,np.load(states) as o:
        DATA.update(tokens=z["token"],scores=z["base"],ids=z["ids"],states=o["local"])
        np.testing.assert_array_equal(DATA["tokens"],o["token"])
    DATA["verify_witness"]=True
    count={"fixture":2,"dev64":64,"test256":256}.get(a.scope,len(DATA["tokens"]))
    order=sorted(range(len(DATA["tokens"])),key=lambda i:hashlib.sha256(("c3-request-cert-v1/"+DATA["tokens"][i]).encode()).digest())[:count]
    tick=monotonic()
    if a.workers==1:
        start_worker();rows=[sample(i) for i in order]
    else:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("fork"),initializer=start_worker) as pool:
            rows=list(pool.map(sample,order,chunksize=1))
    stats={}
    for b in BETAS:
        rec=[r["results"][str(b)] for r in rows]
        stats[str(b)]={"rows":len(rec),"certified":sum(r["certified"] for r in rec),
                       "margin_only":sum(r["margin"] for r in rec),"witnessed":sum(r["witness"] is not None for r in rec),
                       "mean_inspected":float(np.mean([r["old_commands_inspected"] for r in rec]))}
        if stats[str(b)]["certified"]+stats[str(b)]["witnessed"]!=count:
            raise ValueError("Ambiguous coverage")
        if b in (.01,.04):
            arm="online-constrained" if b==.01 else "online-metric-first"
            with np.load(ROOT/"runs/metric-first-history-v1"/panel/(arm+".npz")) as z:
                command=dict(zip(z["token"].tolist(),z["action_id"].tolist()))
            for r in rows:
                if r["results"][str(b)]["certified"] and command[r["token"]]!=r["base"]:
                    raise ValueError("The verified issued command violates a certificate")
    DEST.mkdir(parents=True,exist_ok=True)
    out={"status":"PASS","scope":a.scope,"source_panel":panel,"rows":count,"workers":a.workers,
         "wall_s":monotonic()-tick,"summed_worker_s":sum(r["elapsed_s"] for r in rows),"aggregates":stats,
         "source_sha":{str(p.relative_to(ROOT)):sha(p) for p in (menu,states,ROOT/"notes/complete-dictionary-certificate.md",ROOT/"src/request_action_invariance.py")},
         "records":rows}
    atomic_json(DEST/(a.scope+".json"),out)
    print(a.scope,stats,out["wall_s"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scope",choices=("fixture","dev64","test256","test-full","hard-full"))
    p.add_argument("--workers",type=int,default=1)
    main(p.parse_args())
