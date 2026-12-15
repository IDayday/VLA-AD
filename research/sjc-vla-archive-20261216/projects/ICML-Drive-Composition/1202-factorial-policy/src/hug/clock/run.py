"""Run registered anchored, free and locally smoothed clocks through identical closed-loop infrastructure."""
from pathlib import Path
import hashlib
import importlib.util
import os
import shutil
import sys

HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]
ROOT=SRC.parent
PROJECTION=HERE.parent/"projection"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__=="__main__":
    if len(sys.argv)<2 or Path(sys.argv[1]).name!=sys.argv[1] or sys.argv[1] in (".","..",""):
        raise SystemExit("Specify an output directory name")
    frozen=ROOT/"logs/hug"/sys.argv[1]/"frozen-code"
    frozen.mkdir(parents=True,exist_ok=True)
    sources={SRC/"operators.py":"operators.py",SRC/"projection/comparators.py":"comparators.py",
             SRC/"projection/clock_policy.py":"method.py"}
    for original,name in sources.items():
        dest=frozen/name
        if not dest.exists():
            shutil.copy2(original,dest)
    os.environ.update(HUG_FACTOR_FROZEN=str(frozen),HUG_PROJECTION_FROZEN=str(frozen))
    spec=importlib.util.spec_from_file_location("projection_runner",PROJECTION/"run.py")
    runner=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.HERE=HERE
    runner.__file__=__file__
    runner.METHOD=SRC/"projection/clock_policy.py"
    runner.ARMS=("anchored","free_clock","retime")
    previous=runner.base.protocol
    def protocol(cases):
        value=previous(cases)
        value["frozen_clock"]="Observed initial speed (feasibility clipped), free-control monotone cubic, or local 3-point speed smoother. All use RL geometry."
        value["hashes"].update({str(p):sha(frozen/name) for p,name in sources.items()})
        value["hashes"].update({str(p):sha(p) for p in (PROJECTION/"actor.py",PROJECTION/"run.py")})
        return value
    runner.base.protocol=protocol
    runner.main()
