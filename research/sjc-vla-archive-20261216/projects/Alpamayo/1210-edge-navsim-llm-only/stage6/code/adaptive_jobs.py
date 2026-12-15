"""Submit only policy-approved continuation batches and final NAVHARD evaluations."""
from pathlib import Path
import json
import subprocess
import time
from omegaconf import OmegaConf
from source_data import ROOT,read,write,digest
from submit_campaign import cloud_lease

CANON=ROOT/"runs/selected65k-v2-b192-e04-r2"
GROUP="edge1210-s6-adaptive-v1"
POOL=ROOT.parents[2]/"compute-pool"
MAIN=POOL/"pools/main"
JOBS=["dlc1eyurd7t0qa1g","dlc1jonuvfsbuhmc","dlc19z22h7q4016k"]


def submit(ident,argv):
    target=MAIN/"tasks"/(ident+".json")
    if target.exists():
        return read(target)
    row=json.loads(subprocess.check_output([str(POOL/"bin/pool"),"submit","--id",ident,"--group",GROUP,
        "--priority",("-1100" if ident.rsplit("-r",1)[-1].isdigit() else "-1000"),"--exclusive","--gpus","16","--cpus","160","--mem-gb","1380" if "navhard" in ident else "1250",
        "--cwd",str(ROOT),"--label","mode=production","--timeout-seconds","43200","--stall-seconds","1800",*argv],text=True))
    write(ROOT/"records/adaptive-queue"/(ident+".json"),row)
    return row


def navtest(epoch):
    ident=f"{GROUP}-navtest-v2-e{epoch:02}"
    args=["--require-status",str(ROOT/"records/adaptive-policy-v2.json")+"=PASS",
          "--require-status",str(CANON/"train"/f"epoch-{epoch:02}.json")+"=PASS",
          "--code",str(ROOT/"code/eval_stage6.py"),"--","/bin/bash",str(ROOT/"code/entry.sh"),"eval",str(CANON),str(epoch)]
    return submit(ident,args)



def foreign_allocations(jobs):
    occupied=[]
    for job in jobs:
        live=read(MAIN/"nodes"/(job+"-master-0")/"LIVE.json")
        for task in live.get("tasks",[]):
            if not task["id"].startswith("edge1210-s6-"):
                occupied.append(dict(job=job,task=task["id"]))
    return occupied


def release_reserved_nodes(after_epoch,purpose):
    path=ROOT/"records/current-batch-handoff.json"
    if not path.exists():return
    reservation=read(path)
    if reservation.get("status") not in ("PREPARED","SCORING") or reservation["after_epoch"]!=after_epoch:return
    jobs=reservation["training_jobs"]
    assert not foreign_allocations(jobs), "Reserved node has unrelated in-flight work; leave it running"
    replies=[]
    for job in jobs:
        reply=json.loads(subprocess.check_output([str(POOL/"bin/pool"),"node","accept",job+"-master-0"],text=True))
        replies.append(dict(job=job,reply=reply))
    reservation.update(status="RELEASED",purpose=purpose,released_at=time.time(),replies=replies)
    write(path,reservation)


def extension(end,jobs=None):
    authorization=ROOT/"records/training-authorization.json"
    assert authorization.exists() and read(authorization)["status"]=="RUN", "Training is held pending user notification"
    start=end-2
    name=f"e{start+1:02}-{end:02}"
    record=ROOT/"records/adaptive-batches"/(name+".json")
    if record.exists():
        queued=read(record)
        root=Path(queued["attempt"])
        if not (root/"start.json").exists():
            write(root/"start.json",dict(status="PASS",decision_end_epoch=start))
        release_reserved_nodes(start,"continued_training")
        return queued
    jobs=jobs or read(ROOT/"records/active-training-cluster.json")["jobs"]
    occupied=foreign_allocations(jobs)
    if occupied:return dict(status="WAITING_FOR_NODES",jobs=jobs,occupied=occupied,planned_end_epoch=end)
    lease=cloud_lease(jobs,43200)
    if lease["checkpoint_deadline"]-time.time()<1744*5.3+1200:
        return dict(status="NEEDS_NODES",lease=lease,planned_end_epoch=end)
    root=ROOT/"runs"/("extension-"+name)
    (root/"config").mkdir(parents=True,exist_ok=True)
    cfg=OmegaConf.load(CANON/"config/formal.yaml")
    cfg.model.pretrained_model_name_or_path=str(ROOT.parent.parent/"public/models/Alpamayo2-Edge")
    cfg.callbacks.audit._target_="epoch_only_audit.EpochOnlyAudit"
    cfg.callbacks.audit.stop_after_epoch=end
    cfg.callbacks.audit.checkpoint_deadline=lease["checkpoint_deadline"]
    cfg.trainer.num_train_epochs=end
    cfg.trainer.learning_rate=1e-6
    cfg.trainer.warmup_steps=100
    cfg.trainer.resume_from_checkpoint=str(CANON/"train"/f"checkpoint-{start*872}")
    cfg.trainer.run_name="edge1210-extension-"+name
    config=root/"config/formal.yaml"
    OmegaConf.save(cfg,config)
    write(root/"roster.json",read(CANON/"roster.json"))
    meta=read(CANON/"roster-accepted.json")
    meta.update(roster=str(root/"roster.json"),epochs=end,total_optimizer_steps=end*872,config_sha256=digest(config))
    write(root/"roster-accepted.json",meta)
    write(root/"cluster.json",dict(mode="formal",job_ids=jobs,pods=[j+"-master-0" for j in jobs],canonical_run=str(CANON)))
    files=[ROOT/"code"/n for n in ["adaptive_node_v3.py","adaptive_train_v3.sh","adaptive_train_v3.py",
           "epoch_only_audit.py","campaign_audit_v2.py","checkpoint_stage6.py","weighted_joint.py","weighted_data.py","environment.sh"]]
    tasks=[]
    for rank,job in enumerate(jobs):
        ident=f"{GROUP}-{name}-r{rank}"
        args=["--require-path",f"/dev/shm/edge1210-stage6-{job}-master-0",
              "--require-status",str(root/"start.json")+"=PASS",
              "--require-status",str(CANON/"train"/f"epoch-{start:02}.json")+"=PASS",
              "--env","STAGE5_TRANSPORT=rdma-host","--env","STAGE5_STAGED_ALLREDUCE=1","--env","PCCL_ALGO=Ring","--env","PCCL_PROTO=Simple",
              "--env",f"STAGE6_SCHEDULE_START_STEP={start*872}","--env","STAGE6_SCHEDULE_STEPS=1744"]
        for file in [*files,config,root/"cluster.json",root/"roster-accepted.json"]:args+=["--code",str(file)]
        args+=["--","/bin/bash","-c",'source "$1"\nexec "$PY" -B "$2" formal "$3" "$4"',
              "extension",str(ROOT/"code/environment.sh"),str(ROOT/"code/adaptive_node_v3.py"),str(root),str(rank)]
        submit(ident,args);tasks.append(ident)
    for epoch in (start+1,end):navtest(epoch)
    result=dict(status="SUBMITTED",epochs=[start+1,end],attempt=str(root),tasks=tasks,jobs=jobs,lease=lease,
                schedule=dict(start=start*872,length=1744,warmup=100,llm_peak=1e-6,expert_peak=4e-6,min_lr_rate=.01))
    write(record,result)
    write(ROOT/"records/active-training-cluster.json",dict(status="PASS",jobs=jobs,run=str(root),group=GROUP,tasks=tasks,priority=-1100))
    write(root/"start.json",dict(status="PASS",decision_end_epoch=start))
    release_reserved_nodes(start,"continued_training")
    return result


def final_navhard(end,decision):
    gate=ROOT/"records/adaptive-terminal.json"
    write(gate,dict(status="PASS",last_epoch=end,decision=decision))
    tasks=[]
    for epoch in range(1,end+1):
        ident=f"{GROUP}-navhard-e{epoch:02}"
        args=["--require-status",str(gate)+"=PASS","--require-status",str(CANON/"train"/f"epoch-{epoch:02}.json")+"=PASS",
              "--code",str(ROOT/"code/navhard_adaptive.py"),"--","/bin/bash","-c",
              'source "$1"\nexec /usr/local/bin/python3 -B "$2" "$3" "$4"',
              "navhard",str(ROOT/"code/environment.sh"),str(ROOT/"code/navhard_adaptive.py"),str(CANON),str(epoch)]
        submit(ident,args);tasks.append(ident)
    write(ROOT/"records/adaptive-navhard-queue.json",dict(status="SUBMITTED",last_epoch=end,tasks=tasks))
    release_reserved_nodes(end,"final_navhard")
    return tasks
