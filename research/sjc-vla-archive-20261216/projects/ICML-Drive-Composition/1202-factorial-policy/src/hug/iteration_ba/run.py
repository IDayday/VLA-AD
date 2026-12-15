"""Supplement original BA to the registered nonofficial solver panel, reusing its native BB."""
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
FREEZE=ROOT/"logs/hug/uncapped-ba16-a1/freeze.json"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__=="__main__":
    if len(sys.argv)<2 or Path(sys.argv[1]).name!=sys.argv[1] or sys.argv[1] in ("",".",".."):
        raise SystemExit("Specify an output directory name")
    frozen=ROOT/"logs/hug"/sys.argv[1]/"frozen-code"
    frozen.mkdir(parents=True,exist_ok=True)
    sources={ROOT/"logs/hug/h81-a1/frozen-code/operators.py":"operators.py",SRC/"projection/clock_policy.py":"method.py",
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
    runner.METHOD=SRC/"projection/clock_policy.py"
    runner.ARMS=("ba",)
    previous=runner.base.protocol
    if not json.loads(FREEZE.read_bytes())["pass_before_0710"]:
        raise RuntimeError("This follow-up did not satisfy its time admission")
    select_base=runner.base.select
    def select(scenarios,arms,seed,all_configs):
        if scenarios or arms!=["ba"] or seed!=20261122:
            raise ValueError("Only the registered 16 BA episodes may run")
        if not scenarios:
            scenarios=[x["scenario_id"] for x in json.loads(ROSTER.read_bytes())["cases"]]
        cases=select_base(scenarios,arms,seed,False)
        for case in cases:
            case["controller_budget"]="nonofficial_convergence_or_100_iterations_no_wall_limit"
        return cases
    def protocol(cases):
        value=previous(cases)
        value.update(nonofficial=True,controller_sensitivity="Disable only 0.05 s wall limit. Retain 100 iterations and 1e-6 input convergence, original warm start, dynamics, scoring and controller conversion.",
                     outcomes="Add BA only to the same 16 preregistered reconstructions; compare to previously registered uncapped BB and same-roster official BA/BB, including the change of contrast.")
        value["hashes"].update({str(p):sha(frozen/name) for p,name in sources.items()})
        value["hashes"].update({str(p):sha(p) for p in (PROJECTION/"actor.py",PROJECTION/"run.py",HERE.parent/"actions.py",HERE.parent/"iteration/run.py",ROSTER,FREEZE)})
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
    runner.base.configure=configure
    runner.base.select=select
    runner.base.protocol=protocol
    runner.main()
