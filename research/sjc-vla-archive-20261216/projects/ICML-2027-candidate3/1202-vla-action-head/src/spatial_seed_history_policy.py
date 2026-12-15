"""Replay fixed request-history and online arms on each original seed's own K64."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from time import monotonic

import numpy as np

import credit_inertia as inertia
from cotrain_history_policy import chain_edges
from credit_inertia_agentinput import OVERLAP_STEPS, tracker_state
from credit_inertia_agentinput_export import load_arrays, pack
from spatial_seed_history import ARMS, OUT, PANEL_SIZES, SEEDS, contract, name, panel


def initialize(runtime):
    global TRACKER
    inertia.CACHE=runtime
    TRACKER=inertia.Tracker()


def physics(i):
    state=VIEWS["local"][i]
    now=tracker_state(state[-1])
    before=tracker_state(state[-2],prior=True)
    request=[]
    online=[]
    for j in range(3):
        ids=VIEWS["menu"][i,j]
        prior=int(VIEWS["prior_id"][i,j])
        current=TRACKER.run(now,TRACKER.vocabulary[ids])
        req=np.ones(64,dtype=bool)
        if prior>=0:
            old=TRACKER.run(before,TRACKER.vocabulary[prior:prior+1])
            req=TRACKER.comfort_matrix(old,current,OVERLAP_STEPS)[0]
            if i<4:
                a=np.repeat(old[:,OVERLAP_STEPS:],len(ids),axis=0)
                b=current[:,:-OVERLAP_STEPS]
                exact=TRACKER.comfort.ego_is_two_frame_extended_comfort(a,b,np.arange(a.shape[1])*.1)
                np.testing.assert_array_equal(req,exact)
        graph=np.ones((64,64),dtype=bool)
        if EDGES[i]>=0:
            prev=VIEWS["menu"][EDGES[i],j]
            earlier=TRACKER.run(before,TRACKER.vocabulary[prev])
            graph=TRACKER.comfort_matrix(earlier,current,OVERLAP_STEPS)
            if i<4:
                a=earlier[[1,27],OVERLAP_STEPS:]
                b=current[[5,31],:-OVERLAP_STEPS]
                exact=TRACKER.comfort.ego_is_two_frame_extended_comfort(a,b,np.arange(a.shape[1])*.1)
                np.testing.assert_array_equal(graph[[1,27],[5,31]],exact)
        request.append(req)
        online.append(np.packbits(graph.reshape(-1)))
    return np.stack(request),np.stack(online)


def policy(scope,workers):
    global VIEWS,EDGES

    root=OUT/scope
    start=monotonic()
    stamp=contract(scope)
    proof=inertia.read(root/"INFERENCE.json")
    path=root/"requests.npz"
    if (proof["status"],proof["contract"],proof["sha256"])!=("PASS",stamp,inertia.identity(path)):
        raise ValueError("Missing authentic independently checked seed inference")
    VIEWS=load_arrays(path)
    rows=panel(scope)
    if VIEWS["token"].tolist()!=[r["token"] for r in rows]:
        raise ValueError("The chronological schedule and request input refer to different populations")
    EDGES,order=chain_edges(rows)
    with ProcessPoolExecutor(max_workers=min(workers,len(rows)),initializer=initialize,
                             initargs=(root/"native-runtime",),mp_context=multiprocessing.get_context("fork")) as pool:
        phys=list(pool.map(physics,range(len(rows)),chunksize=6))
    request=np.stack([v[0] for v in phys])
    packed=np.stack([v[1] for v in phys])
    online=np.unpackbits(packed,axis=-1).reshape(len(rows),3,64,64).astype(bool)
    vocabulary=inertia.load_vocabulary()
    policies=[]
    selected=[]
    menus=VIEWS["menu"]
    score=VIEWS["score"]
    for j,seed in enumerate(SEEDS):
        for mode,beta in ARMS:
            if mode=="base":
                slots=score[:,j].argmax(-1)
            elif mode=="request":
                slots=np.array([inertia.choose(q,b,beta) for q,b in zip(score[:,j],request[:,j],strict=True)])
            else:
                slots=np.zeros(len(rows),dtype=np.int16)
                for i in order:
                    prev=EDGES[i]
                    allowed=online[i,j,slots[prev]] if prev>=0 else None
                    slots[i]=inertia.choose(score[i,j],allowed,beta)
            command=menus[np.arange(len(rows)),j,slots]
            if mode=="base":
                np.testing.assert_array_equal(command,VIEWS["chosen"][:,j])
            key=name(seed,mode,beta)
            file=root/(key+".npz")
            pack(file,token=VIEWS["token"],action_id=command,poses=vocabulary[command],interval=.1)
            policies.append({"name":key,"path":str(file),"interval":.1})
            selected.append(command)
    pack(root/"choices.npz",token=VIEWS["token"],action=np.stack(selected,axis=1),online_prior=EDGES,
         request_compatible=request,online_compatible_packed=packed,
         names=np.array([p["name"] for p in policies]))
    inertia.publish(root/"POLICIES.json",{"policies":policies})
    inertia.publish(root/"POLICY-PASS.json",{"status":"PASS","contract":stamp,"conditions":len(policies),
           "manifest_sha256":inertia.identity(root/"POLICIES.json"),"choices_sha256":inertia.identity(root/"choices.npz"),
           "online_adjacent_edges":int((EDGES>=0).sum()),"request_prior_per_seed":(VIEWS["prior_id"]>=0).sum(0).tolist(),
           "seconds":monotonic()-start,"scores_opened":0})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope",required=True,choices=PANEL_SIZES)
    p.add_argument("--workers",type=int,required=True)
    a=p.parse_args()
    if not 1<=a.workers<=48:
        p.error("Use the task's CPU allocation")
    policy(a.scope,a.workers)
