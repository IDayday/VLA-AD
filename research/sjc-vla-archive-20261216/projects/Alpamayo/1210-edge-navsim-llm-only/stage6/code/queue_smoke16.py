"""Submit only the authorized single-node smoke to the shared pool."""
from pathlib import Path
import json
import subprocess
from omegaconf import OmegaConf
from configure_stage6 import configure,LOCAL
from source_data import ROOT,read,write,digest

RUN=ROOT/"runs/selected65k-v2-smoke16"
POOL=ROOT.parents[2]/"compute-pool"
IDENT="edge1210-s6-smoke16-v1"
if __name__=="__main__":
    cfgpath=configure(RUN,"multicard-smoke",read(LOCAL/"roster.json")*80,2)
    cfg=OmegaConf.load(cfgpath)
    cfg.trainer.gradient_accumulation_steps=12
    OmegaConf.save(cfg,cfgpath)
    meta=read(RUN/"roster-accepted.json")
    meta["config_sha256"]=digest(cfgpath)
    write(RUN/"roster-accepted.json",meta)
    cmd=[str(POOL/"bin/pool"),"submit","--id",IDENT,"--group",IDENT,"--priority","-1000",
         "--exclusive","--gpus","16","--cpus","160","--mem-gb","1250","--cwd",str(ROOT),
         "--label","mode=production","--require-path","/dev/shm/edge1210-stage6-eval",
         "--require-status",str(ROOT/"records/dsw-objectives.json")+"=PASS",
         "--require-status",str(ROOT/"records/sampling-accepted.json")+"=PASS",
         "--timeout-seconds","14400","--stall-seconds","1800"]
    files=[ROOT/"code"/p for p in ["entry.sh","environment.sh","train.sh","smoke16.py","weighted_joint.py",
           "weighted_data.py","checkpoint_stage6.py"]]
    files += [ROOT.parent/"stage5/code"/p for p in ["node_entry.py","partial_joint.py","profiled_train.py",
              "mixed_data.py","formal_audit.py","stage5_audit.py","stage5_state.py","screen.py"]]
    files += [cfgpath,RUN/"roster-accepted.json"]
    for file in files:cmd.extend(["--code",str(file)])
    cmd.extend(["--","/bin/bash","-c",'source "$1"\nexec "$PY" -B "$2" "$3"',
                "smoke16",str(ROOT/"code/environment.sh"),str(ROOT/"code/smoke16.py"),str(RUN)])
    old=POOL/"pools/main/tasks"/(IDENT+".json")
    assert not old.exists(),"Use a distinct identity for any changed task"
    result=json.loads(subprocess.check_output(cmd,text=True))
    write(RUN/"queue.json",result)
    write(ROOT/"records/smoke16-queue.json",dict(id=IDENT,priority=-1000,run=str(RUN),status="SUBMITTED",
          global_batch=192,nodes=1,formal_submitted=False))
    print(IDENT,flush=True)
