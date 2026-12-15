"""Queue a checkpoint continuation on three verified, reserved main-pool nodes."""
import json,sys
from pathlib import Path
from omegaconf import OmegaConf
from source_data import ROOT,read,write,digest
from submit_campaign import cloud_lease
CANON=ROOT/'runs/selected65k-v2-b192-e04-r2'
POOL=ROOT.parents[2]/'compute-pool'
if __name__=='__main__':
 assert read(ROOT/"records/training-authorization.json")["status"]=="RUN", "Training is held pending user notification"
 name=sys.argv[1]
 jobs=read(ROOT/'records/active-training-cluster.json')['jobs']
 assert len(jobs)==len(set(jobs))==3
 receipt=read(CANON/'train/resume-ready.json')
 assert receipt['status']=='PASS' and receipt['step']%872==0
 run=ROOT/'runs'/name
 assert not (run/'start.json').exists()
 lease=cloud_lease(jobs,43200)
 cfg=OmegaConf.load(CANON/'config/formal.yaml')
 assert receipt['step']<3488,'Use the batch-specific schedule if rotating an extension'
 cfg.callbacks.audit._target_='epoch_only_audit.EpochOnlyAudit'
 cfg.callbacks.audit.checkpoint_deadline=lease['checkpoint_deadline']
 cfg.trainer.resume_from_checkpoint=receipt['checkpoint']
 (run/'config').mkdir(parents=True,exist_ok=True)
 config=run/'config/formal.yaml';OmegaConf.save(cfg,config)
 write(run/'roster.json',read(CANON/'roster.json'))
 meta=read(CANON/'roster-accepted.json');meta.update(roster=str(run/'roster.json'),config_sha256=digest(config))
 write(run/'roster-accepted.json',meta)
 write(run/'cluster.json',dict(mode='formal',job_ids=jobs,pods=[j+'-master-0' for j in jobs],canonical_run=str(CANON),priority=-1100))
 files=[ROOT/'code'/n for n in ['adaptive_node_v2.py','adaptive_train_v2.sh','adaptive_train_v2.py','epoch_only_audit.py','campaign_audit_v2.py','checkpoint_stage6.py','weighted_joint.py','weighted_data.py','environment.sh']]+[config,run/'cluster.json',run/'roster-accepted.json']
 group='edge1210-s6-'+name
 manifests=[]
 for rank,job in enumerate(jobs):
  node=POOL/'pools/main/nodes'/(job+'-master-0')
  live=read(node/'LIVE.json');hello=read(node/'HELLO.json');binding=read(POOL/'pools/main/bindings'/(job+'-master-0.json'))
  assert live['status']=='DRAINED' and not live['tasks'] and not live['unresolved']
  assert binding['instance_id']==job and binding['status']=='BOUND' and hello['fingerprint']==binding['fingerprint']
  ident=f'{group}-r{rank}'
  cmd=[str(POOL/'bin/pool'),'submit','--id',ident,'--group',group,'--priority','-1100','--exclusive','--gpus','16','--cpus','160','--mem-gb','1250','--cwd',str(ROOT),'--label','mode=production','--require-path',f'/dev/shm/edge1210-stage6-{job}-master-0','--require-status',str(run/'start.json')+'=PASS','--env','STAGE5_TRANSPORT=rdma-host','--env','STAGE5_STAGED_ALLREDUCE=1','--env','PCCL_ALGO=Ring','--env','PCCL_PROTO=Simple','--timeout-seconds','43200','--stall-seconds','1800']
  for file in files:cmd+=['--code',str(file)]
  cmd+=['--','/bin/bash','-c','source "$1"\nexec "$PY" -B "$2" formal "$3" "$4"','handoff',str(ROOT/'code/environment.sh'),str(ROOT/'code/adaptive_node_v2.py'),str(run),str(rank)]
  path=ROOT/'records/node-rotation'/name/f'submit-r{rank}.json'
  write(path,dict(pool=str(POOL/'pools/main'),tasks=[dict(id=ident,argv=cmd)],receipt=str(path.with_name(f'submitted-r{rank}.json'))));manifests.append(str(path))
 record=dict(status='PREPARED',run=str(run),jobs=jobs,manifests=manifests,lease=lease,from_step=receipt['step'],through_epoch=4,group=group,original_schedule_preserved=True)
 write(ROOT/'records/node-rotation'/name/'prepared.json',record)
 print(json.dumps(record))
