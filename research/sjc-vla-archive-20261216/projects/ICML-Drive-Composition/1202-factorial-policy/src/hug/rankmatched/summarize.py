"""Construct and independently check the four rank-matched uncapped policy cells."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from domains import source_map
from executed import ROOT,METRICS,metrics,read,save
from iteration_ba.summarize import series
from confirmation.summarize import OFFICIAL,estimate
from exposure import audit
from reproduce import ARMS,EFFECTS

RUNS={"ba":("uncapped-ba16-a1","hug16-uncapped-ba-a1"),"bba":("uncapped-bba16-a1","hug16-uncapped-bba-a1"),
      "bab":("rankmatched-bab16-v1","hug16-rankmatched-bab-v1"),"bb":("rankmatched-bb16-v1","hug16-rankmatched-bb-v1")}
def main():
    out=ROOT/RUNS["bab"][0]
    components={arm:series(run,arm) for arm,(run,_) in RUNS.items()}
    assignments={}
    for arm,(run,task) in RUNS.items():
        q=audit(run,task)
        assignments[arm]={r["reconstruction"]:r for r in q["episode_assignments"] if r["arm"]==arm}
    keys=sorted(components["ba"][0]);origins=source_map()["rows"];table=[]
    extension={arm:[] for arm in ("ba","bab")}
    ref=read(ROOT/RUNS["ba"][0]/"rank-00/solver-settings.json")
    for arm,(run,_) in RUNS.items():
        settings=sorted((ROOT/run).glob("rank-*/solver-settings.json"))
        if len(settings)!=16 or any(read(p)!=ref for p in settings):raise ValueError("Solver receipts differ")
    for k in keys:
        auditrow=[assignments[a][k] for a in ARMS]
        if len({(r["rank"],r["uuid"],r["scenario_id"],r["seed"]) for r in auditrow})!=1:raise ValueError("The four cells are not on the same physical device")
        receipts={a:v[1][k] for a,v in components.items()}
        c=receipts["bb"]["case"]
        signatures={(r["case"]["yaml_sha256"],r["simulator_seed"],r["evidence"]["first_input_sha256"],r["evidence"]["first_noise_sha256"],r["evidence"]["first_reasoning_sha256"]) for r in receipts.values()}
        if len(signatures)!=1:raise ValueError("Initial scenario, simulator or model state changed")
        n=min(r["frames"] for r in receipts.values())
        cells={}
        for a,r in receipts.items():
            state=components[a][0][k];e=assignments[a][k]
            device_key=hashlib.sha256(("HUG-rankmatched-revision-v1/"+e["uuid"]).encode()).hexdigest()[:16]
            cells[a]=dict(run=RUNS[a][0],frames=r["frames"],rank=e["rank"],physical_device_key=device_key,
                measurements=dict(whole=metrics(state,r["frames"]),four_way_common_prefix=metrics(state,n),official=r["score"]))
            if a in extension:
                tails=[]
                for line in (Path(r["episode"])/"factor-plans.jsonl").open():
                    trace=json.loads(line)
                    lengths=[np.linalg.norm(np.diff(np.asarray(trace[key])[4:40:5,:2],axis=0,prepend=np.zeros((1,2))),axis=1).sum() for key in ("il","rl")]
                    tails.append(float(max(0.,lengths[0]-lengths[1])))
                cells[a]["four_second_tangent_extension"]=dict(decisions=len(tails),used_steps=sum(t>1e-10 for t in tails),mean_m=float(np.mean(tails)))
                extension[a].extend(tails)
        table.append(dict(reconstruction=k,dataset=c["dataset"],source_group=origins[k]["source_group"],scenario_id=c["scenario_id"],
                          action_seed=c["seed"],simulator_seed=receipts["bb"]["simulator_seed"],four_way_common_steps=n,cells=cells))
    if len(keys)!=16:raise ValueError("Expected 16 unique reconstructions")
    dst=out/"rankmatched-four-cells.jsonl"
    tmp=dst.with_suffix(".tmp");tmp.write_text("".join(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n" for r in table));tmp.replace(dst)
    ds=[r["dataset"] for r in table];src=[r["source_group"] for r in table]
    spans={}
    for span,fields in (("whole",METRICS),("four_way_common_prefix",METRICS),("official",OFFICIAL)):
        spans[span]={}
        for field in fields:
            y={a:np.asarray([r["cells"][a]["measurements"][span][field] for r in table],dtype=float) for a in ARMS}
            eff={}
            for tag,coeff in EFFECTS.items():
                v=sum(c*y[a] for c,a in zip(coeff,ARMS) if c)
                eff[tag]=estimate(v,ds,src)
            spans[span][field]=dict(cells={a:float(np.nanmean(v)) for a,v in y.items()},contrasts=eff)
    summary=out/"rankmatched-factorial-effects.json"
    save(summary,dict(n=16,actual_same_rank_and_physical_device=16,same_first_input_noise_reasoning=16,same_64_solver_receipts=True,
         design="Post-review exploratory four-cell comparison on one fixed 16-reconstruction roster. Every cell uses the same raw RL geometry. A/B denote IL/RL. The 50ms wall limit is removed in all four conditions, retaining the 100-iteration limit and 1e-6 tolerance.",
         cells={a:RUNS[a][0] for a in ARMS},contrast_order=list(ARMS),contrast_coefficients=EFFECTS,estimates=spans,
         repeat=read(ROOT/RUNS["bb"][0]/"native-repeat-identity.json"),source_groups=len(set(src)),
         observed_native_four_second_tangent_extension={a:dict(n=len(v),used_steps=sum(t>1e-10 for t in v),mean_m=float(np.mean(v)),p95_m=float(np.quantile(v,.95)),max_m=float(np.max(v))) for a,v in extension.items()},
         receipt_scope="Same physical PPU per reconstruction, different calendar intervals; closed-loop states can diverge after control intervention. Official HD is available on full episodes; matched-window endpoints derive from executed motion."))
    for span,field in (("whole","p95_abs_jerk_mps3"),("four_way_common_prefix","p95_abs_jerk_mps3"),("whole","mean_speed_mps"),("four_way_common_prefix","mean_speed_mps"),("whole","collision_free"),("whole","route_complete"),("official","hdscore")):
        subprocess.run([sys.executable,"-I","-B",HERE/"reproduce.py",dst,"--span",span,"--metric",field,"--verify-summary",summary],cwd="/",stdout=subprocess.DEVNULL,check=True)
    save(out/"rankmatched-portable-verification.json",dict(checks=7,contrasts_per_check=7,absolute_tolerance=1e-12,
        verified_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (dst,summary,HERE/"reproduce.py")}))
    print("Accepted four cells, 16 matched devices, 7 independent metric/span checks across seven contrasts.")
if __name__=="__main__":main()
