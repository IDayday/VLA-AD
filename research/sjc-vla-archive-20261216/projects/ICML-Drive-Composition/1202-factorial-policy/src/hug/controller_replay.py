"""Locate commands from divergent HUGSIM density runs on the frozen iLQR iterate sequence."""
from dataclasses import replace
from pathlib import Path
import json
import pickle
import sys
from unittest.mock import patch

import numpy as np

OLD=Path("/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation")
VENDOR=OLD/"vendor/HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e"
sys.path[:0]=[str(OLD/"frozen_code/r006"),str(VENDOR)]
from hg_controller_diagnosis import corrected_control
from sim.ilqr import lqr

ROOT=Path(__file__).resolve().parents[2]/"logs/hug"
SCENE="pandaset/scene-033-easy-00"
STEP=2

def source(name,arm):
    root=next((ROOT/name/"episodes"/SCENE/"20261122"/arm).glob("attempt-*"))
    rows=[json.loads(l) for l in (root/"factor-plans.jsonl").read_text().splitlines()]
    with (root/"data.pkl").open("rb") as inp:
        frames=pickle.load(inp)[0]["frames"]
    return rows,frames

def steering_after(frames,rows,step):
    # HUGSIM saves -theta in ego_box[6] and uses the new steering and velocity in explicit yaw dynamics.
    dyaw=frames[step-1]["ego_box"][6]-frames[step]["ego_box"][6]
    return float(np.arctan(dyaw*2.7/(rows[step+1]["ego_speed"]*.25)))

def replay(arm):
    observed={}
    data={}
    for density in ("single","double"):
        rows,frames=source("dsw-density-paired-"+density,arm)
        before=steering_after(frames,rows,STEP-1)
        after=steering_after(frames,rows,STEP)
        plan=np.array(rows[STEP]["submitted"])
        state=dict(ego_velo=rows[STEP]["ego_speed"],ego_steer=before)
        data[density]=(plan,state)
        observed[density]=np.array([rows[STEP+1]["ego_accel"],(after-before)/.25])
    np.testing.assert_array_equal(data["single"][0],data["double"][0])
    if data["single"][1]!=data["double"][1]:
        raise ValueError("The two controller states differ before the first divergence")
    plan,state=data["single"]
    params=replace(lqr.solver_params,max_solve_time=None)
    solver=lqr.ILQRSolver(solver_params=params,warm_start_params=lqr.warm_start_params)
    def enumerate_iterates(reference,current):
        return [iteration.input_trajectory[0].tolist() for iteration in solver.solve(current,reference)]
    with patch.object(lqr,"plan2control",enumerate_iterates):
        actions=np.array(corrected_control(plan,state))
    matches={}
    for d,command in observed.items():
        errors=np.abs(actions-command).max(axis=1)
        idx=int(np.argmin(errors))
        matches[d]=dict(observed=command.tolist(),closest_iterate=idx,command=actions[idx].tolist(),max_error=float(errors[idx]),
                        adjacent_difference=[float(np.abs(actions[j]-command).max()) for j in (max(0,idx-1),min(len(actions)-1,idx+1))])
    return dict(arm=arm,decision_step=STEP,input_state=state,official_wall_limit_s=lqr.solver_params.max_solve_time,
                computed_iterates=len(actions),comparison=matches)

if __name__=="__main__":
    result=[replay(mode) for mode in ("low","rlsmooth")]
    path=ROOT/"dsw-density-paired-double"/"controller-replay.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
