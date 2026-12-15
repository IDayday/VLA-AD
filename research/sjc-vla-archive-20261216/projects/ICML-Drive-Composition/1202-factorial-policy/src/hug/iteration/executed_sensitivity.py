"""Compare changes in actual motion under time-limited and iteration-controlled HUGSIM."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]/"logs/hug"
ARMS=("aa","bb","anchored","phase_rl")
METRICS=("collision_free","route_complete","complete_without_collision","route_completion","duration_s","mean_speed_mps",
         "p95_abs_accel_mps2","p95_abs_jerk_mps3","braking_fraction")

def outcomes(run):
    return {(v["case"]["scenario_id"],v["case"]["seed"],v["case"]["arm"]):v for v in
            (json.loads(l) for l in (ROOT/run/"executed-motion-cases.jsonl").read_text().splitlines())}

def main():
    non=outcomes("uncapped16-a1")
    full={}
    for kind in ("h81-a1","clock81-a1","calibrated81-a1"):
        full.update(outcomes(kind))
    keys=sorted({k[:2] for k in non})
    domains=[non[k+("bb",)]["case"]["dataset"] for k in keys]
    groups=[[i for i,dd in enumerate(domains) if dd==d] for d in sorted(set(domains))]
    if [len(g) for g in groups]!=[4]*4:
        raise ValueError("Expected the registered balanced panel")
    rng=np.random.default_rng(20261202)
    boot=np.column_stack([rng.choice(ids,(10000,len(ids))) for ids in groups])
    def est(y):
        return dict(mean=float(y.mean()),interval=np.quantile(y[boot].mean(axis=1),[.025,.975]).tolist())
    out={}
    for arm in ARMS:
        info={}
        for span,bb in (("whole","bb"),("common_prefix","bb_common_prefix")):
            info[span]={}
            for metric in METRICS:
                deltas=[]
                for table in (full,non):
                    pairs=[table[k+(arm,)] for k in keys]
                    deltas.append(np.array([r[span][metric]-r[bb][metric] for r in pairs]))
                info[span][metric]=dict(official_arm_minus_bb=est(deltas[0]),iteration_arm_minus_bb=est(deltas[1]),
                                        change_of_contrast=est(deltas[1]-deltas[0]))
        out[arm]=info
    result=dict(n=16,groups=4,methods=out,specification="Matched reconstructions; 10000 within-domain paired bootstrap draws. Each controller uses its own native RL episodes.")
    target=ROOT/"uncapped16-a1"/"stopping-rule-executed-motion.json"
    target.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
