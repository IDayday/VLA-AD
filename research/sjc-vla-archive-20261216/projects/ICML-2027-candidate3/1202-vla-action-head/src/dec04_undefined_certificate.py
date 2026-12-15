"""Audit a numerically undefined counterfactual by isolating its individual commands."""
import argparse
import socket

import numpy as np

from credit_inertia import Tracker
from credit_inertia_agentinput import OVERLAP_STEPS, tracker_state
from dec04_node import NODE
from pack_labels import atomic_json
from residual_panel import ROOT, read, sha


OUTPUT=ROOT/"evidence/resume-1204/request-certificate"
BETAS=(.005,.01,.04)


def valid_tracks(tracker, state, ids, invalid):
    try:
        tracks=tracker.run(state,tracker.vocabulary[ids])
    except (np.linalg.LinAlgError,FloatingPointError,ValueError) as error:
        if (isinstance(error,ValueError) and not isinstance(error,np.linalg.LinAlgError)
                and "Invalid official LQR output" not in str(error)):
            raise
        if len(ids)==1:
            invalid.append({"id":int(ids[0]),"error":type(error).__name__})
            return
        mid=len(ids)//2
        yield from valid_tracks(tracker,state,ids[:mid],invalid)
        yield from valid_tracks(tracker,state,ids[mid:],invalid)
        return
    yield ids,tracks


def diagnose(token):
    directory=ROOT/"cache/agentinput-inertia-v1/NAVHARD"
    menu=directory/"current/menu.npz"
    observations=directory/"observation/observed.npz"
    if sha(menu)!=read(menu.parent/"PASS.json")["menu_sha256"] or sha(observations)!=read(observations.parent/"PASS.json")["source_sha256"]:
        raise ValueError("Unexpected frozen menu or request")
    with np.load(menu) as m,np.load(observations) as o:
        np.testing.assert_array_equal(m["token"],o["token"])
        ix=m["token"].tolist().index(token)
        ids=m["ids"][ix];q=m["base"][ix].astype(float);local=o["local"][ix]
    tr=Tracker()
    current=tr.run(tracker_state(local[-1]),tr.vocabulary[ids])
    previous=tracker_state(local[-2],prior=True)
    base=int(ids[q.argmax()])
    n=len(tr.vocabulary)
    if n!=8192:raise ValueError("Unexpected prior vocabulary")
    invalid=[];seen=np.zeros(n,dtype=np.int8)
    changed={b:0 for b in BETAS};witness={}
    for start in range(0,n,64):
        for choices,tracks in valid_tracks(tr,previous,np.arange(start,min(start+64,n)),invalid):
            seen[choices]+=1
            ec=tr.comfort_matrix(tracks,current,OVERLAP_STEPS)
            for beta in BETAS:
                action=ids[(q[None,:]+beta*np.log(.01+.99*ec)).argmax(axis=1)]
                diff=np.flatnonzero(action!=base)
                changed[beta]+=len(diff)
                if len(diff) and beta not in witness:
                    previous_id=int(choices[diff[0]])
                    single=tr.run(previous,tr.vocabulary[[previous_id]])
                    checked=int(ids[(q+beta*np.log(.01+.99*tr.comfort_matrix(single,current,OVERLAP_STEPS)[0])).argmax()])
                    if checked!=action[diff[0]] or checked==base:raise ValueError("Witness did not reproduce in isolation")
                    witness[beta]={"previous_id":previous_id,"issued_id":checked}
    for d in invalid:seen[d["id"]]+=1
    np.testing.assert_array_equal(seen,np.ones(n,dtype=np.int8))
    return {"token":token,"base":base,"prior_domain":n,"invalid_prior":invalid,"defined_prior_count":n-len(invalid),
            "by_strength":{str(b):{"different_decisions":changed[b],"first_independently_replayed_witness":witness.get(b),
                                "classification":"witnessed" if changed[b] else "unresolved" if invalid else "certified"} for b in BETAS}}


def main(site):
    if (site=="dlc")!=(socket.gethostname()==NODE):
        raise ValueError("Audit site does not match the registered execution context")
    hard=read(OUTPUT/"hard-full-safe.json")
    missing=[r["token"] for r in hard["records"] if any("unresolved" in v for v in r["result"].values())]
    rows=[diagnose(t) for t in missing]
    api={}
    for scope,path,field in (("TEST","test-full.json","results"),("NAVHARD","hard-full-safe.json","result")):
        records=read(OUTPUT/path)["records"]
        run=ROOT/"evidence/resume-1204/stream-agent"/scope
        if sha(run/"streaming.npz")!=read(run/"PASS.json")["predictions"]:raise ValueError("Changed deployed calls")
        with np.load(run/"streaming.npz") as z:
            expected=dict(zip(z["token"].tolist(),z["action_id"].tolist(),strict=True))
        accepted=[r for r in records if r[field]["0.04"]["certified"]]
        matched=sum(expected[r["token"]]==r["base"] for r in accepted)
        if matched!=len(accepted):raise ValueError("Certified action differs from the raw API output")
        api[scope]={"certified":len(accepted),"identical_actual_streaming":matched}
    payload={"status":"PASS","site":site,"host":socket.gethostname(),"previous_audit":sha(OUTPUT/"hard-full-safe.json"),
             "all_original_numerical_abstentions":rows,"actual_api_at_beta_004":api}
    if site=="dlc":
        prior=read(OUTPUT/"isolated-undefined-dsw.json")
        if prior["all_original_numerical_abstentions"]!=rows or prior["actual_api_at_beta_004"]!=api:
            raise ValueError("Independent node and DSW diagnostics differ")
        payload["dsw_sha256"]=sha(OUTPUT/"isolated-undefined-dsw.json")
    atomic_json(OUTPUT/("isolated-undefined-"+site+".json"),payload)
    print([(r["token"],r["defined_prior_count"],r["by_strength"]) for r in rows],api,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site",choices=("dsw","dlc"))
    main(parser.parse_args().site)
