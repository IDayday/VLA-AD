"""Publish the three Pod-bound trainers and independently eligible epoch evaluations."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import json
import importlib.util
import subprocess

from omegaconf import OmegaConf
from configure_stage6 import RUN as PREPARED,LOCAL,configure
from source_data import ROOT,read,write,digest

spec=importlib.util.spec_from_file_location("stage5_submission",ROOT.parent/"stage5/code/submit.py")
stage5_submission=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage5_submission)
cloud_lease=stage5_submission.cloud_lease

POOL=ROOT.parents[2]/"compute-pool"
MAIN=POOL/"pools/main"
JOBS=("dlc1eyurd7t0qa1g","dlc1jonuvfsbuhmc","dlc19z22h7q4016k")
RUN=ROOT/"runs/selected65k-v2-b192-e04-r2"
TRIAL=ROOT/"runs/selected65k-v2-smoke48-r2"
GROUP="edge1210-s6-selected65k-v2-r2"
PRIORITY=-1000


def checked_nodes():
    now=datetime.now(timezone.utc)
    for job in JOBS:
        pod=job+"-master-0"
        live=read(MAIN/"nodes"/pod/"LIVE.json")
        hello=read(MAIN/"nodes"/pod/"HELLO.json")
        binding=read(MAIN/"bindings"/(pod+".json"))
        assert (now-datetime.fromisoformat(live["time"])).total_seconds()<180
        assert hello["fingerprint"]==binding["fingerprint"] and binding["status"]=="BOUND"
        assert live["instance_id"]==binding["instance_id"]==job and len(hello["devices"])==16


def prepare():
    checked_nodes()
    assert read(ROOT/"records/preparation-accepted.json")["status"]=="PASS"
    current=read(ROOT/"current.json")
    assert digest(ROOT/current["evidence"])==current["evidence_sha256"]
    rows=[]
    for k in ("navsim","pdm"):
        item=current[k]
        assert digest(ROOT/item["path"])==item["sha256"]
        subset=read(ROOT/item["path"])
        assert len(subset)==item["rows"]
        rows+=subset
    assert read(PREPARED/"roster.json")==rows and len(rows)==167328
    lease=cloud_lease(list(JOBS),43200)
    write(ROOT/"records/formal-lease.json",lease)
    for root,mode,data,epochs in ((TRIAL,"multicard-smoke",read(LOCAL/"roster.json")*80,2),
                                  (RUN,"formal",rows,4)):
        assert not (root/"start.json").exists(),"A released attempt must not be edited"
        config=configure(root,mode,data,epochs)
        cfg=OmegaConf.load(config)
        cfg.callbacks.audit._target_="campaign_audit_v2.CampaignAudit"
        if mode=="formal":
            cfg.callbacks.audit.checkpoint_deadline=lease["checkpoint_deadline"]
        OmegaConf.save(cfg,config)
        meta=read(root/"roster-accepted.json")
        meta["config_sha256"]=digest(config)
        write(root/"roster-accepted.json",meta)
        write(root/"cluster.json",dict(mode=mode,job_ids=list(JOBS),pods=[j+"-master-0" for j in JOBS],
               layout=dict(global_batch=192,micro_batch=1,epochs=epochs),transport="rdma-host",
               gradient_schedule="staged",priority=PRIORITY))
    write(ROOT/"records/formal-authorization.json",dict(status="PASS",time=datetime.now(timezone.utc).isoformat(),
         user_instruction="Train on the original three nodes. Evaluations may use any eligible pool node.",
         jobs=list(JOBS),epochs=4,global_batch=192,priority=PRIORITY))


def commands():
    base=[str(POOL/"bin/pool"),"submit","--group",GROUP,"--priority",str(PRIORITY),
          "--exclusive","--gpus","16","--cpus","160","--mem-gb","1250","--cwd",str(ROOT),
          "--label","mode=production","--stall-seconds","1800"]
    local=[ROOT/"code"/n for n in ("entry.sh","environment.sh","train.sh","node_stage6.py",
           "weighted_joint.py","weighted_data.py","checkpoint_stage6.py","campaign_audit_v2.py")]
    upstream=[ROOT.parent/"stage5/code"/n for n in ("node_entry.py","partial_joint.py","profiled_train.py",
           "mixed_data.py","formal_audit.py","stage5_audit.py","stage5_state.py","screen.py")]
    upstream+=[ROOT.parent/"code/joint.py"]
    for mode,root,gate,prefix in (
        ("multicard-smoke",TRIAL,ROOT/"records/preparation-accepted.json","smoke48"),
        ("formal",RUN,ROOT/"records/smoke48-accepted.json","train")):
        for rank,job in enumerate(JOBS):
            ident=f"{GROUP}-{prefix}-r{rank}"
            cmd=[*base,"--id",ident,"--timeout-seconds","43200","--require-path",
                 f"/dev/shm/edge1210-stage6-{job}-master-0",
                 "--require-status",str(gate)+"=PASS",
                 "--require-status",str(root/"start.json")+"=START",
                 "--env","STAGE5_TRANSPORT=rdma-host","--env","STAGE5_STAGED_ALLREDUCE=1",
                 "--env","PCCL_ALGO=Ring","--env","PCCL_PROTO=Simple"]
            for file in [*local,*upstream,root/"config"/(mode+".yaml"),root/"cluster.json",root/"roster-accepted.json"]:
                cmd+=["--code",str(file)]
            cmd+=["--","/bin/bash",str(ROOT/"code/entry.sh"),"train",mode,str(root),str(rank)]
            yield dict(id=ident,kind=prefix,rank=rank,cmd=cmd)
    for kind in ("navtest","navhard"):
        for epoch in range(1,5):
            ident=f"{GROUP}-{kind}-e{epoch:02}"
            cmd=[*base,"--id",ident,"--timeout-seconds","10800","--require-path",
                 str(ROOT.parent.parent/"1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python"),
                 "--require-status",str(RUN/"start.json")+"=START",
                 "--require-status",str(RUN/"train"/f"epoch-{epoch:02}.json")+"=PASS"]
            files=[ROOT/"code"/f for f in ("entry.sh","environment.sh","eval_stage6.py","navhard_stage6.py")]
            if kind=="navhard":
                cmd[cmd.index("--mem-gb")+1]="1380"
            files+=[ROOT.parent/"stage5/code"/f for f in ("eval_stage5.py","stage5_state.py","screen.py")]
            for file in files:cmd+=["--code",str(file)]
            cmd+=["--","/bin/bash",str(ROOT/"code/entry.sh"),"eval" if kind=="navtest" else "navhard",str(RUN),str(epoch)]
            yield dict(id=ident,kind=kind,epoch=epoch,seed=20261121,cmd=cmd)


def queue():
    prepare()
    tasks=list(commands())
    write(ROOT/"records/campaign-preview.json",dict(status="READY",tasks=tasks,priority=PRIORITY))
    for row in tasks:
        assert not (MAIN/"tasks"/(row["id"]+".json")).exists(),row["id"]
    for row in tasks:
        definition=json.loads(subprocess.check_output(row["cmd"],text=True))
        write(ROOT/"records/campaign-queue"/(row["id"]+".json"),definition)
        print("SUBMITTED",row["id"],flush=True)
    write(ROOT/"records/campaign.json",dict(status="SUBMITTED",group=GROUP,priority=PRIORITY,
          jobs=list(JOBS),run=str(RUN),trial=str(TRIAL),
          tasks=[{k:v for k,v in row.items() if k!="cmd"} for row in tasks]))
    for root in (TRIAL,RUN):
        write(root/"start.json",dict(status="START",ranks=3,pods=[j+"-master-0" for j in JOBS]))


if __name__=="__main__":
    queue()
