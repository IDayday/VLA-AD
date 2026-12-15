"""Outcome-blind scenario selection and completion-time admission using only historical durations."""
from collections import Counter, defaultdict
from datetime import datetime,timedelta,timezone
import hashlib
import heapq
import json
from pathlib import Path
import statistics

import yaml


HERE=Path(__file__).resolve().parent
TASK=HERE.parents[2]
LOGS=TASK/"logs/hug"
OUT=LOGS/"confirm48-b1"
POP=Path("/mnt/workspace/Qwen-Drive/1126-batch1-baseline/resources/hugsim.json")
ARCHIVE=Path("/mnt/workspace/Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/hugsim-full")
SEED=20261202
SALT="hugsim-configuration-confirm/1202-v1/"
ARMS=("bb","ba","anchored")

def load(path):
    return json.loads(path.read_bytes())

def sha(data):
    return hashlib.sha256(data).hexdigest()

def write(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)

def selected():
    pop=load(POP)
    earlier=load(LOGS/"h81-a1/protocol.json")["cases"][::4]
    baseline={r["reconstruction"]:r for r in earlier}
    prior={r["scenario_id"] for r in earlier}
    for path in LOGS.glob("dsw-*/protocol.json"):
        prior.update(r["scenario_id"] for r in load(path)["cases"])
    def operational(row):
        payload=Path(row["source"]["path"]).read_bytes()
        if sha(payload)!=row["source"]["sha256"]:
            raise ValueError("Native HUGSIM config hash changed")
        y=yaml.safe_load(payload)
        y.pop("mode",None)
        return sha(json.dumps(y,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode())
    geometry={r["scenario_id"]:operational(r) for r in pop}
    used=defaultdict(set)
    for r in pop:
        if r["scenario_id"] in prior:
            used[r["reconstruction"]].add(geometry[r["scenario_id"]])
    groups=defaultdict(list)
    unused=0
    for r in pop:
        if r["scenario_id"] in prior:continue
        unused+=1
        if geometry[r["scenario_id"]] not in used[r["reconstruction"]]:
            groups[r["reconstruction"]].append(r)
    bydomain=defaultdict(list)
    for recon,rows in groups.items():
        bydomain[rows[0]["dataset"]].append(recon)
    if any(len(recons)<12 for recons in bydomain.values()) or len(bydomain)!=4:
        raise ValueError(f"Insufficient operationally distinct configs {dict((k,len(v)) for k,v in bydomain.items())}")
    def order(field,identity):return sha((SALT+field+"/"+identity).encode())
    chosen=[]
    for d,domain_recons in sorted(bydomain.items()):
        for recon in sorted(domain_recons,key=lambda s:order("reconstruction",s))[:12]:
            r=min(groups[recon],key=lambda row:order("scenario",row["scenario_id"]))
            orig=baseline[recon]
            chosen.append(dict(scenario_id=r["scenario_id"],reconstruction=recon,dataset=d,
                original_scenario=orig["scenario_id"],new_config_sha256=r["source"]["sha256"],
                original_config_sha256=orig["yaml_sha256"],operational_sha256=geometry[r["scenario_id"]],
                original_operational_sha256=geometry[orig["scenario_id"]]))
    return dict(purpose="Confirmatory on-policy decision improvement under changed native scenario config and action seed on reused reconstructions.",
        prior_panel_sha256=sha((LOGS/"h81-a1/protocol.json").read_bytes()),population_sha256=sha(POP.read_bytes()),
        full_population=len(pop),used_names=len(prior),unused_names=unused,
        eligible_distinct_operational_configs=sum(len(v) for v in groups.values()),
        eligible_reconstructions=len(groups),eligible_by_domain={d:len(v) for d,v in bydomain.items()},
        eligibility="Exclude original 81 and prior DSW study smoke names; exclude any same-reconstruction YAML equivalent to a previously used config after removing mode label.",
        salt=SALT,stratification="Lowest salted hash selects 12 reconstructions per domain, then one new config by independent scenario-name hash.",
        seed=SEED,arms=list(ARMS),primary="BA minus BB in full-episode P95 actual longitudinal absolute jerk.",
        secondary="Matched-time jerk, mean executed speed, actual collision freedom, route completion and official HD. Registered anchored single-head comparator.",
        selection_data="Only native configuration metadata and previous roster identifiers were used. Runtime estimate reads frame counts, no scores.",cases=chosen)

def mean_seconds(cases,head_stats,rate=2.25,reset_s=5.,startup_s=110.):
    # Reproduce the existing workers' strided first choice and dynamic remainder.
    n=len(cases)
    prefs=[list(range(rank,n,16))+list(range(n)) for rank in range(16)]
    occupied=set()
    ranks=[(0.,i) for i in range(16)]
    heapq.heapify(ranks)
    finish=0.
    while len(occupied)<n:
        ready,rank=heapq.heappop(ranks)
        j=next(k for k in prefs[rank] if k not in occupied)
        occupied.add(j)
        c=cases[j]
        available=head_stats[c["scenario_id"]]
        if c["arm"]=="aa":frames=available["il"]
        elif c["arm"]=="bb":frames=available["rl"]
        else:frames=statistics.mean(available.values())
        end=ready+reset_s+rate*frames
        heapq.heappush(ranks,(end,rank));finish=max(finish,end)
    return (finish+startup_s)/60

def admission(spec):
    byseed=defaultdict(lambda:defaultdict(dict))
    for f in ARCHIVE.glob("part-*/rank-??/*/eval/acceptance.json"):
        for receipt in load(f)["evidence"]:
            c=receipt["case"]
            byseed[c["seed"]][c["scenario_id"]][c["model"].removeprefix("qwen-")]=receipt["evidence"]["decisions"]
    originals={d:load(LOGS/d/"protocol.json")["cases"] for d in ("h81-a1","projection81-a1","clock81-a1","calibrated81-a1","replay16-a1","uncapped16-a1","pace81-a1")}
    chosen=[dict(scenario_id=c["scenario_id"],arm=a) for c in sorted(spec["cases"],key=lambda z:z["scenario_id"]) for a in ARMS]
    originals["confirm48-b1"]=chosen
    durations={d:{str(s):mean_seconds(c,h) for s,h in byseed.items()} for d,c in originals.items()}
    scale=[]
    for d in ("h81-a1","projection81-a1","clock81-a1"):
        usage=load(LOGS/d/"utilization/summary.json")
        minutes=usage["allocated_gpu_hours"]*60/16
        scale.append(minutes/durations[d]["20261122"])
    # High historical seed and maximum observed full-job prediction error.
    calib=max(1,max(scale))
    fresh=["calibrated81-a1","replay16-a1","uncapped16-a1","pace81-a1","confirm48-b1"]
    central={d:statistics.median(durations[d].values())*statistics.median(scale) for d in fresh}
    upper={d:max(durations[d].values())*calib for d in fresh}
    now=datetime.now(timezone(timedelta(hours=8)))
    start=datetime.fromisoformat(load(Path('/mnt/workspace/compute-pool/pools/main/claims/icml-drive-composition-1202-hug81-calibrated-a1/STARTED.json'))["time"])
    ongoing=(now-start).total_seconds()/60
    # The public raw job has a measured 10min warm floor, 15-30min owner wall-clock estimate.
    central_total=max(0.,central[fresh[0]]-ongoing)+sum(central[d] for d in fresh[1:])+20
    upper_total=max(0.,upper[fresh[0]]-ongoing)+sum(upper[d] for d in fresh[1:])+30
    deadline=now.replace(hour=7,minute=10,second=0,microsecond=0)
    return dict(estimated_at=now.isoformat(),historical_prediction_minutes=durations,
                observed_to_predicted_ratios=scale,queued_panel_estimate_minutes=central,queued_panel_high_estimate_minutes=upper,
                duration_inputs="Durations only from archived three-seed native runs; 2.25 s per step, 5 s reset, 110 s launch, existing strided/work-steal queue, calibrated on three completed present study panels.",
                public_raw_minutes=dict(central=20,high=30),
                public_raw_basis="Owner reports DSW 0.539 and 0.612 seconds per scene for two inputs respectively; balanced 16 devices give 10 warm min and 15-30 elapsed min including startup and reads.",
                central_finish=(now+timedelta(minutes=central_total)).isoformat(),conservative_finish=(now+timedelta(minutes=upper_total)).isoformat(),
                deadline=deadline.isoformat(),pass_before_0710=now+timedelta(minutes=upper_total)<deadline,
                uncertainty="The two estimates are schedule projections, not guarantees; changing policy and seed can alter terminal time. All previously planned essential work precedes this optional arm panel.")

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    p=OUT/"selection.json"
    if p.exists():
        spec=load(p)
    else:
        spec=selected()
        write(p,spec)
    f=OUT/"admission.json"
    if not f.exists():
        write(f,admission(spec))
    a=load(f)
    print(spec["eligible_distinct_operational_configs"],spec["eligible_reconstructions"],spec["eligible_by_domain"])
    print(a["central_finish"],a["conservative_finish"],a["pass_before_0710"],a["queued_panel_high_estimate_minutes"])
