"""Count request-local certificates and actual-start counterexamples for exactly the same windows."""
import numpy as np

from dec04_interrupted_memory import DEST,chains
from dec04_reachable_starts import OUT
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha


def summarize(eligible,cert,witness):
    if cert&witness:raise ValueError("A request-local proof and an actual counterexample intersect")
    n=len(eligible);yes=len(eligible&cert);no=len(eligible&witness);remaining=n-yes-no
    return {"eligible":n,"request_local_sufficient":yes,"two_attainable_different":no,
            "neither_of_these_tests":remaining,"retrospective_unique_for_allowed_starts":n-no}


def main():
    with np.load(DEST/"TEST/support.npz") as x:
        tokens=x["token"];edges=x["edges"]
        eligible={tokens[edges[e,1]] for _,path in chains(len(tokens),edges) for e in path[2:]}
    if len(eligible)!=6876:raise ValueError("Changed three-edge NAVTEST population")
    path=ROOT/"evidence/resume-1204/request-certificate/test-full.json";r=read(path)
    if r["status"]!="PASS" or {v["token"] for v in r["records"]}!=set(tokens):
        raise ValueError("Incomplete request-local certificate run")
    groups={};sources={str(path.relative_to(ROOT)):sha(path)}
    for key,rate in (("01","0.01"),("04","0.04")):
        cert={v["token"] for v in r["records"] if v["results"][rate]["certified"]}
        if len(cert)!=r["aggregates"][rate]["certified"]:raise ValueError("Certificate counts disagree")
        counter=OUT/("VLA-TEST-"+key+"-witnesses.json")
        wit={v["target"] for v in read(counter)}
        groups["VLA-"+key]=summarize(eligible,cert,wit);sources[str(counter.relative_to(ROOT))]=sha(counter)
    data=ROOT/"cache/world4scorer-public/full";requests=data/"requests.npz";audit=data/"mechanism/audited-chains.npz"
    with np.load(requests) as a:
        q=np.sort(a["base"][:,3].astype(float),axis=1)
        cert=set(a["token"][q[:,-1]-q[:,-2]>np.log(100.)])
    if len(cert)!=4:raise ValueError("Published score-margin count differs")
    with np.load(audit) as a:
        if set(a["token"])!=eligible:raise ValueError("Different public-planner cohort")
        matched=set(a["token"][a["certified_transition"]])
    counter=OUT/"World4Scorer-witnesses.json";wit={v["target"] for v in read(counter)}
    groups["World4Scorer-all"]=summarize(eligible,cert,wit)
    groups["World4Scorer-exact"]=summarize(matched,cert,wit)
    for source in (requests,audit,counter):sources[str(source.relative_to(ROOT))]=sha(source)
    atomic_json(OUT/"same-population.json",{"status":"PASS","groups":groups,"sources":sources,
      "meaning":"Third category is not resolved by the current-request proof or counterexample. Exhaustive starts on the given recorded chain agree there. Arbitrary starts outside that chain remain unobserved."})
    print(groups,flush=True)


if __name__=="__main__":main()
