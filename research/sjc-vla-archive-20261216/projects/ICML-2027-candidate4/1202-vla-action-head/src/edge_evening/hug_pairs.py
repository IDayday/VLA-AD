"""Align full HUGSIM runs by frozen scenario, initial cameras, state, seed and reconstruction."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

T = Path(__file__).resolve().parents[2]
PREVIOUS = T/"runtime/edge-hugsim"
RECENT = T/"runtime/edge-evening/hugsim"
OUT = T/"results/evening-scorecard/hugsim"
METRICS = ("hdscore","rc","nc","dac","ttc","c","pdms")

def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()
def write(p, value):
    p.parent.mkdir(exist_ok=True,parents=True)
    temp = p.with_suffix(".tmp");temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");temp.replace(p)

def folders():
    formal=PREVIOUS/"formal-v1"; raw=PREVIOUS/"proposals-v1"
    for arm in ("expert","bc","main"):
        yield "strict_upstream",arm,formal,formal/"complete.json"
    for arm in ("native-soft-mix","winner","teacher-native-soft-mix"):
        yield "strict_upstream",arm,raw/arm,raw/arm/"rollouts-ready.json"
    for manifest in sorted(RECENT.glob("*/*/full/complete.json")):
        location=manifest.parent;yield location.parents[1].name,location.parent.name,location,manifest

def episode(path):
    accept=read(path); official=path.with_name("COMPLETE.json"); case=read(official)
    if accept["scenario_id"]!=case["scenario_id"] or sha(official)!=accept["official_receipt_sha256"] or case["status"]!="complete":
        raise ValueError(f"Invalid native episode receipt {path}")
    if sha(path.with_name("OFFICIAL_METRICS.json"))!=case["official_metrics_sha256"]:
        raise ValueError("Native simulator scores changed")
    first=hashlib.sha256(json.dumps(accept["first"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return case["scenario_id"],dict(first=first,scenario=case["yaml_sha256"],seed=case["simulator_seed"],
        session_seed=case["session_seed"],controller=case["controller"],reconstruction=case["reconstruction"],
        receipt=accept["official_receipt_sha256"],metrics={k:case["raw_official_scores"][k] for k in METRICS})

def load(controller,arm,location,manifest):
    if not manifest.is_file():return None
    proof=read(manifest)
    path=OUT/"episodes"/controller/(arm+".json")
    if path.is_file():
        current=read(path)
        if current["proof"]!=sha(manifest):raise ValueError("Evaluated episode population changed")
        return current
    leaves=sorted((location/"episodes"/arm).glob("*/*/accepted.json"))
    if len(leaves)!=436:raise ValueError(f"Missing episodes after completion: {arm} {len(leaves)}")
    with ThreadPoolExecutor(10) as pool:rows=dict(pool.map(episode,leaves))
    if len(rows)!=436 or {x["controller"] for x in rows.values()}!={controller} or {x["session_seed"] for x in rows.values()}!={20261122}:
        raise ValueError("Incorrect controller, session seed or scenario coverage")
    expected=proof.get("scores",proof.get("metrics",{}).get(arm,{}));m=np.mean([r["metrics"]["hdscore"] for r in rows.values()])
    if expected and "hdscore" in expected and abs(m-expected["hdscore"])>1.e-9:raise ValueError("Manual mean conflicts with native HD")
    ledger=dict(proof=sha(manifest),source=str(manifest.relative_to(T)),episodes=rows);write(path,ledger);return ledger

def main():
    arms={}
    for controller,k,loc,manifest in folders():
        v=load(controller,k,loc,manifest)
        if v:arms[(controller,k)]=v
    if not arms:return
    ordered=sorted(next(iter(arms.values()))["episodes"])
    aligned={}; signatures={}
    for (controller,k),model in arms.items():
        rows=model["episodes"]
        if set(rows)!=set(ordered):raise ValueError("Altered scenario list")
        for t in ordered:
            r=rows[t]
            design=(r["first"],r["scenario"],r["seed"],r["reconstruction"])
            pair=(controller,t)
            if signatures.setdefault(pair,design)!=design:raise ValueError("Different conditions within the same controller: "+k)
        aligned[(controller,k)]=np.array([[rows[t]["metrics"][m] for m in METRICS] for t in ordered],dtype=float)
    base=next(iter(arms.values()))["episodes"];g,ix,cnt=np.unique([base[t]["reconstruction"] for t in ordered],return_inverse=True,return_counts=True)
    if len(g)!=81:raise ValueError("Unexpected reconstruction coverage")
    draws=np.random.default_rng(271160).multinomial(len(g),np.full(len(g),1/len(g)),size=10000)
    denom=(draws@cnt)[:,None]
    def compare(v):
        sums=np.stack([np.bincount(ix,weights=x) for x in v.T],axis=1)
        ci=np.quantile((draws@sums)/denom,[.025,.975],axis=0).T
        return {m:dict(difference=float(x),ci95=y.tolist()) for m,x,y in zip(METRICS,v.mean(0),ci,strict=True)}
    results={}
    for c in sorted({k[0] for k in aligned}):
        policy={k:p for (ctrl,k),p in aligned.items() if c==ctrl}
        means={k:dict(zip(METRICS,p.mean(0).tolist(),strict=True)) for k,p in policy.items()}
        pairs={}
        for a in policy:
            for b in ("expert","winner","native-soft-mix","teacher-native-soft-mix","main","world-point-v2","drivor-mean","kinematic-signed","compact-continuation","local-hard-behavior","local-nominee","local-same-epsilon-ungated","local-same-epsilon-hard"):
                if b in policy and a!=b:pairs[a+" minus "+b]=compare(policy[a]-policy[b])
        results[c]=dict(scores=means,comparisons=pairs,proofs={k:arms[(c,k)]["proof"] for k in policy})
    cross={}
    other={"strict_upstream","corrected_heading_v1"}
    if other.issubset(results):
        pairs=all(signatures[("strict_upstream",t)]==signatures[("corrected_heading_v1",t)] for t in ordered)
        for k in results["strict_upstream"]["scores"].keys()&results["corrected_heading_v1"]["scores"].keys():
            cross[k]=dict(matched_initial_images_ego_and_seed=pairs,corrected_minus_strict=compare(aligned[("corrected_heading_v1",k)]-aligned[("strict_upstream",k)]))
    write(OUT/"paired.json",dict(episodes=len(ordered),reconstructions=len(g),scenario_uniform=True,bootstrap_reconstructions=10000,protocols=results,controller_sensitivity=cross))
    print({c:{k:round(v["hdscore"],5) for k,v in j["scores"].items()} for c,j in results.items()},flush=True)
if __name__=="__main__":main()
