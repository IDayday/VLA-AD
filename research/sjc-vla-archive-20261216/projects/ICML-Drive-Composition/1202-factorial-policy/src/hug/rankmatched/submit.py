"""Gate the two registered sequential revision jobs on their real DSW acceptance."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
logs=ROOT/"logs/hug"
smoke=logs/"dsw-rankmatched-revision-smoke"
acc=json.loads((smoke/"acceptance.json").read_bytes())
settings=(smoke/"rank-00/solver-settings.json").read_bytes()
prior=(logs/"uncapped16-a1/rank-00/solver-settings.json").read_bytes()
if [r["case"]["arm"] for r in acc["receipts"]]!=["bb","bab"] or not acc["complete"] or json.loads(settings)!=json.loads(prior):
    raise ValueError("Both real DSW arms must pass with the registered solver")
for arm in ("bb","bab"):
    out=logs/f"rankmatched-{arm}16-v1"
    checked={"original_smoke_acceptance_sha256":hashlib.sha256((smoke/"acceptance.json").read_bytes()).hexdigest(),
             "settings_equal_original":True,"episodes":[dict(arm=r["case"]["arm"],scenario=r["case"]["scenario_id"],frames=r["frames"],trace_sha256=r["evidence"]["trace_sha256"]) for r in acc["receipts"]]}
    (out/"smoke-gate.json").write_text(json.dumps(checked,indent=2)+"\n")
    alias=f"hug16-rankmatched-{arm}-v1"
    args=[sys.executable,"-B","src/infra/pool_tasks.py","submit","--name",alias,"--gpus","16","--cpus","64","--mem-gb","640","--priority","66","--timeout-seconds","2400","--no-fill","--after","hug16-uncapped-bba-a1" if arm=="bb" else "hug16-rankmatched-bb-v1"]
    cod=[*("src/hug/rankmatched/"+v for v in ("run.py","run.sh","actor.py","project.py","verify_actions.py")),"src/hug/run.py","src/hug/projection/run.py","src/hug/projection/actor.py","src/hug/iteration_bba/run.py",
         *(str((out/v).relative_to(ROOT)) for v in ("freeze.json","protocol.json","adapter-equivalence.json","smoke-gate.json"))]
    for f in cod:args.extend(["--code",f])
    args.extend(["--","/bin/bash","{workspace}/ICML-Drive-Composition/1202-factorial-policy/src/hug/rankmatched/run.sh",out.name])
    subprocess.run(args,cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    print(alias, "submitted",flush=True)
