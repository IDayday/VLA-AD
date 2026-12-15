"""Prospective 48-reconstruction confirmation, changed native configuration and one new seed."""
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
REGISTERED=ROOT/"logs/hug/confirm48-b1"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

if __name__=="__main__":
    if len(sys.argv)<2 or Path(sys.argv[1]).name!=sys.argv[1] or sys.argv[1] in ("",".",".."):
        raise SystemExit("Specify a single output directory name")
    selection=json.loads((REGISTERED/"selection.json").read_bytes())
    admission=json.loads((REGISTERED/"admission.json").read_bytes())
    if not admission["pass_before_0710"] or selection["seed"]!=20261202 or len(selection["cases"])!=48:
        raise ValueError("Unadmitted confirmation panel")
    formal=sys.argv[1]=="confirm48-b1"
    frozen=ROOT/"logs/hug"/sys.argv[1]/"frozen-code"
    frozen.mkdir(parents=True,exist_ok=True)
    sources={ROOT/"logs/hug/h81-a1/frozen-code/operators.py":"operators.py",ROOT/"logs/hug/clock81-a1/frozen-code/method.py":"method.py"}
    for original,name in sources.items():
        dest=frozen/name
        if not dest.exists():
            shutil.copy2(original,dest)
        if sha(dest)!=sha(original):
            raise RuntimeError("Source hash differs from the original deployed policy")
    os.environ.update(HUG_FACTOR_FROZEN=str(frozen),HUG_PROJECTION_FROZEN=str(frozen))
    spec=importlib.util.spec_from_file_location("projection_runner",PROJECTION/"run.py")
    runner=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.HERE=HERE
    runner.__file__=__file__
    runner.METHOD=ROOT/"logs/hug/clock81-a1/frozen-code/method.py"
    runner.ARMS=("bb","ba","anchored")
    previous=runner.base.protocol
    select_base=runner.base.select
    def select(scenarios,arms,seed,all_configs):
        if seed!=selection["seed"]:
            raise ValueError("The confirmation action seed differs from registration")
        if formal and (scenarios or arms!=selection["arms"]):
            raise ValueError("The confirmation cohort and arms are immutable")
        if not scenarios:
            scenarios=[x["scenario_id"] for x in selection["cases"]]
        cases=select_base(scenarios,arms,seed,False)
        if formal:
            hashes={a["scenario_id"]:a["new_config_sha256"] for a in selection["cases"]}
            if len(cases)!=144 or any(c["yaml_sha256"]!=hashes[c["scenario_id"]] for c in cases):
                raise ValueError("Scenario identities changed relative to outcome-blind registration")
        return cases
    def protocol(cases):
        v=previous(cases)
        v.update(confirmation=selection["primary"],purpose="New native config on 48 reused reconstructions, 12 from each source; new action seed 20261202.",
                 comparators="Fresh raw RL BB and frozen one-head anchored clock on each new native configuration.",
                 scope="New configuration and policy seed change together. No independent capture-session or separate seed/config attribution.")
        v["hashes"].update({str(p):sha(frozen/n) for p,n in sources.items()})
        v["hashes"].update({str(p):sha(p) for p in (REGISTERED/"selection.json",REGISTERED/"admission.json",HERE/"register.py",PROJECTION/"run.py",PROJECTION/"actor.py")})
        return v
    runner.base.select=select
    runner.base.protocol=protocol
    if "--seed" not in sys.argv:
        sys.argv.extend(["--seed",str(selection["seed"])])
    runner.main()
