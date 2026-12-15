"""Resume the unchanged four-epoch schedule after the epoch-one policy handoff."""
from pathlib import Path
import json
import subprocess
from omegaconf import OmegaConf
from source_data import ROOT,read,write,digest

CANON=ROOT/"runs/selected65k-v2-b192-e04-r2"
ATTEMPT=ROOT/"runs/selected65k-v2-epoch-only-e02-04"
GROUP="edge1210-s6-adaptive-v1"
POOL=ROOT.parents[2]/"compute-pool"
JOBS=["dlc1eyurd7t0qa1g","dlc1jonuvfsbuhmc","dlc19z22h7q4016k"]
if __name__=="__main__":
    cfg=OmegaConf.load(CANON/"config/formal.yaml")
    cfg.callbacks.audit._target_="epoch_only_audit.EpochOnlyAudit"
    cfg.trainer.resume_from_checkpoint=str(CANON/"train/checkpoint-872")
    (ATTEMPT/"config").mkdir(parents=True,exist_ok=True)
    config=ATTEMPT/"config/formal.yaml"
    OmegaConf.save(cfg,config)
    write(ATTEMPT/"roster.json",read(CANON/"roster.json"))
    meta=read(CANON/"roster-accepted.json")
    meta.update(roster=str(ATTEMPT/"roster.json"),config_sha256=digest(config))
    write(ATTEMPT/"roster-accepted.json",meta)
    write(ATTEMPT/"cluster.json",dict(mode="formal",job_ids=JOBS,pods=[j+"-master-0" for j in JOBS],canonical_run=str(CANON)))
    files=[ROOT/"code"/n for n in ["adaptive_node.py","adaptive_train.sh","adaptive_train.py",
        "epoch_only_audit.py","campaign_audit_v2.py","checkpoint_stage6.py","weighted_data.py","weighted_joint.py","environment.sh"]]
    tasks=[]
    for rank,job in enumerate(JOBS):
        ident=f"{GROUP}-e02-04-r{rank}"
        cmd=[str(POOL/"bin/pool"),"submit","--id",ident,"--group",GROUP,"--priority","-1000",
             "--exclusive","--gpus","16","--cpus","160","--mem-gb","1250","--cwd",str(ROOT),
             "--label","mode=production","--require-path",f"/dev/shm/edge1210-stage6-{job}-master-0",
             "--require-status",str(CANON/"train/epoch-01-paused.json")+"=PASS",
             "--env","STAGE5_TRANSPORT=rdma-host","--env","STAGE5_STAGED_ALLREDUCE=1",
             "--env","PCCL_ALGO=Ring","--env","PCCL_PROTO=Simple","--timeout-seconds","43200","--stall-seconds","1800"]
        for f in [*files,config,ATTEMPT/"cluster.json",ATTEMPT/"roster-accepted.json"]:cmd+=["--code",str(f)]
        cmd+=["--","/bin/bash","-c",'source "$1"\nexec "$PY" -B "$2" formal "$3" "$4"',
              "resume",str(ROOT/"code/environment.sh"),str(ROOT/"code/adaptive_node.py"),str(ATTEMPT),str(rank)]
        result=json.loads(subprocess.check_output(cmd,text=True))
        write(ROOT/"records/adaptive-queue"/(ident+".json"),result)
        tasks.append(ident)
    write(ROOT/"records/epoch-only-resume.json",dict(status="SUBMITTED",tasks=tasks,attempt=str(ATTEMPT),
         canonical=str(CANON),checkpoint=str(CANON/"train/checkpoint-872"),same_lr_schedule=True,final_epoch=4))
    print(tasks,flush=True)
