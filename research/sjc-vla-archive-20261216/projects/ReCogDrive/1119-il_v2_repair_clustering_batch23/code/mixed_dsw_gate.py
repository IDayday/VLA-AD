"""Check changed and unchanged slots on real TRAIN/TUNE/TEST scenes."""
from pathlib import Path
import os
import pickle
import subprocess
import sys

import numpy as np

from dispatch_workflows import CODE, ROOT, read, ref, save, stamp


def main():
    p = ROOT/"engineering/mixed_DSW_v1"
    p.mkdir(parents=True,exist_ok=False)
    bank = ROOT/"libraries/spherical_k32/COMPLETE.json"
    base = read(bank)
    fit = read(ROOT/"screening/operators_v1/spherical_k32/fit/COMPLETE.json")
    with Path(fit["fit_data"]["path"]).open("rb") as f:
        raw = pickle.load(f)
    with np.load(base["library"]["path"],allow_pickle=False) as b:
        basis = b["basis"].copy()
        fixed = b["delta"].copy()
    operators={}
    for slot,method in enumerate(("covariance_alignment","gaussian_ot","mlp"),1):
        operator=next(v[0][method] for v in raw["fitted"].values() if method in v[0])
        operators[slot]=(method,operator)
    operator_file = p/"SMOKE_OPERATORS.pkl"
    operator_file.write_bytes(pickle.dumps(dict(operators=operators,basis=basis,D0=base["D0"]),protocol=4))
    spec = p/"SMOKE_BANK.json"
    save(spec,dict(base, name="DSW_mixed_spherical_engineering", source_bank=ref(bank),
                   operator_entry=ref(operator_file),engineering_fixture_only=True))
    subprocess.run([sys.executable,"-u","-B",str(CODE/"mixed_feedback_v2.py"),"worker",str(spec),
                    str(p/"feedback"),"--mode","smoke"],check=True)
    from s0_feedback_v2 import common, score_initialize, score_one

    common.environment(f"mixed_DSW_parity/{os.getpid()}","v2")
    score_initialize()
    physical=read(ROOT.parent/"1106-il_v2_core_ablations_batch16/resources/PHYSICAL_INPUTS.json")
    cases=read(physical["cases"]["path"])["cases"]
    rows=[]
    for path in sorted((p/"feedback/rank0000").glob("*.npz")):
        with np.load(path,allow_pickle=False) as value:
            case=cases[int(value["index"])]
            changed=np.flatnonzero((value["per_scene_delta"]!=fixed).any(1)).tolist()
            assert changed==[1,2,3],changed
            replay=score_one(case,value["trajectories"][:,0])
            error={key: float(np.max(np.abs(value[key]-actual))) for key,actual in replay.items()}
            assert all(v<1e-8 for v in error.values()),error
            rows.append(dict(population=case["population"],case=case["global_index"],changed_slots=changed,
                             score_replay_error=error,feedback=ref(path)))
    assert {r["population"] for r in rows}=={"TRAIN","TUNE","TEST"}
    save(p/"COMPLETE.json",dict(status="PASS_B23_MIXED_S0_DSW",time=stamp(),rows=rows,
         unchanged_slots_reused=30,changed_slots=3,smoke_operators_not_used_for_experiment=True))


if __name__=="__main__":
    main()
