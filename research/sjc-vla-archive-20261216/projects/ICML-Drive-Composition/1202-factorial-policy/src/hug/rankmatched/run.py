"""Rank-matched native BB and supervised range/RL normalized pace for the author revision."""
from dataclasses import asdict,replace
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import shutil
import sys

HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]
ROOT=SRC.parent
PROJECTION=HERE.parent/"projection"
ROSTER=ROOT/"logs/hug/replay16-a1/strata.json"
FORMAL={"rankmatched-bb16-v1":"bb","rankmatched-bab16-v1":"bab"}
FREEZE=ROOT/"logs/hug"/(sys.argv[1] if len(sys.argv)>1 and sys.argv[1] in FORMAL else "rankmatched-bab16-v1")/"freeze.json"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__=="__main__":
    if len(sys.argv)<2 or Path(sys.argv[1]).name!=sys.argv[1] or sys.argv[1] in ("",".",".."):
        raise SystemExit("Specify an output directory name")
    frozen=ROOT/"logs/hug"/sys.argv[1]/"frozen-code"
    frozen.mkdir(parents=True,exist_ok=True)
    sources={ROOT/"logs/hug/h81-a1/frozen-code/operators.py":"operators.py",ROOT/"logs/hug/pace81-a1/frozen-code/operators.py":"method.py",
             SRC/"calibration/policy.py":"calibration_policy.py",ROOT/"results/calibration/fit-v2/fit.json":"fit.json"}
    for original,name in sources.items():
        if not (frozen/name).exists():
            shutil.copy2(original,frozen/name)
    os.environ.update(HUG_FACTOR_FROZEN=str(frozen),HUG_PROJECTION_FROZEN=str(frozen))
    spec=importlib.util.spec_from_file_location("projection_runner",PROJECTION/"run.py")
    runner=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.HERE=HERE
    runner.__file__=__file__
    runner.METHOD=ROOT/"logs/hug/pace81-a1/frozen-code/operators.py"
    runner.ARMS=(FORMAL[sys.argv[1]],) if sys.argv[1] in FORMAL else ("bb","bab")
    previous=runner.base.protocol
    if not json.loads(FREEZE.read_bytes())["admitted"]:
        raise RuntimeError("This follow-up did not satisfy its time admission")
    select_base=runner.base.select
    def select(scenarios,arms,seed,all_configs):
        if (sys.argv[1] in FORMAL and (scenarios or arms!=[FORMAL[sys.argv[1]]])) or seed!=20261122:
            raise ValueError("Only the fixed rankmatched condition may run")
        if not scenarios:
            scenarios=[x["scenario_id"] for x in json.loads(ROSTER.read_bytes())["cases"]]
        cases=select_base(scenarios,arms,seed,False)
        for case in cases:
            case["controller_budget"]="nonofficial_convergence_or_100_iterations_no_wall_limit"
        return cases
    def protocol(cases):
        value=previous(cases)
        value.update(nonofficial=True,controller_sensitivity="Disable only 0.05 s wall limit. Retain 100 iterations and 1e-6 input convergence, original warm start, dynamics, scoring and controller conversion.",
                     outcomes="Post-review author revision on 16 fixed reconstructions. Fit the four-cell RL-geometry budget by normalized-pace comparison, and repeat previous native BB.")
        value["hashes"].update({str(p):sha(frozen/name) for p,name in sources.items()})
        value["hashes"].update({str(p):sha(p) for p in (PROJECTION/"actor.py",PROJECTION/"run.py",HERE.parent/"pace/project.py",HERE.parent/"iteration_ba/run.py",ROSTER,FREEZE)})
        return value
    configure_base=runner.base.configure
    def configure(simulator,private,output,needs_map):
        configure_base(simulator,private,output,needs_map)
        from sim.ilqr import lqr
        official=lqr.solver_params
        if (official.max_solve_time,official.max_ilqr_iterations,official.convergence_threshold)!=(.05,100,1e-6):
            raise ValueError("Reference solver differs from the registered contract")
        new=replace(official,max_solve_time=None)
        lqr.lqr=lqr.ILQRSolver(solver_params=new,warm_start_params=lqr.warm_start_params)
        if lqr.lqr._solver_params.max_solve_time is not None:
            raise RuntimeError("Wall-clock stopping remains active")
        runner.base.write(private/"solver-settings.json",dict(purpose="Nonofficial wall-time sensitivity",
            before=asdict(official),after=asdict(new),warm_start=asdict(lqr.warm_start_params),
            solver_code={str(p):sha(p) for p in (Path(lqr.__file__),Path(lqr.__file__).with_name("lqr_solver.py"))}))
    rank_base=runner.base.rank_run
    def pinned_rank_run(output,rank,world):
        if output.name not in FORMAL:
            return rank_base(output,rank,world)
        if world!=16:
            raise ValueError("The formal paired panel requires all 16 ranks")
        rows=json.loads((output/"protocol.json").read_bytes())["cases"]
        prior=ROOT/"logs/hug/uncapped-ba16-a1"
        accepted=json.loads((prior/"acceptance.json").read_bytes())
        if len(rows)!=16 or not accepted["complete"] or accepted["episodes"]!=16:
            raise ValueError("Paired BA source did not pass its 16 episode gate")
        mapping={r["scenario_id"]:r for r in rows}
        assigned={}
        for log in sorted(prior.glob("worker-*.log")):
            slot=int(log.stem.rsplit("-",1)[1])
            assigned[slot]=[]
            for line in log.open(errors="replace"):
                words=line.split(maxsplit=3)
                if len(words)==4 and words[0] in mapping and words[1]=="ba" and words[2].isdigit():
                    assigned[slot].append(mapping[words[0]])
        flat=[c["scenario_id"] for cset in assigned.values() for c in cset]
        if set(assigned)!=set(range(16)) or sorted(flat)!=sorted(mapping):
            raise ValueError("Cannot map every rank-matched scenario to its observed prior BA rank")
        private=output/f"rank-{rank:02}"
        private.mkdir(exist_ok=True)
        runner.base.write(private/"matched-assignment.json",dict(rank=rank,scenario_ids=[c["scenario_id"] for c in assigned[rank]],
            baseline_log=str(prior/f"worker-{rank:02}.log"),baseline_log_sha256=sha(prior/f"worker-{rank:02}.log")))
        class FixedAssignments(list):
            def __getitem__(self,key):
                return [] if isinstance(key,slice) and key.step is not None else super().__getitem__(key)
        read_base=runner.base.read
        def own_protocol(path):
            if path==output/"protocol.json":
                return {"cases":FixedAssignments(assigned[rank])}
            return read_base(path)
        runner.base.read=own_protocol
        # Preserve global map initialization for each rank, as in the original BA run.
        runner.base.configure=lambda sim,folder,out,needs_map:configure(sim,folder,out,any(r["load_HD_map"] for r in rows))
        return rank_base(output,rank,world)
    runner.base.rank_run=pinned_rank_run
    runner.base.configure=configure
    runner.base.select=select
    runner.base.protocol=protocol
    runner.main()
