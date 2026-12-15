"""Prepare unchanged training continuation across two public compute pools."""
import json,subprocess
from pathlib import Path
from omegaconf import OmegaConf
from source_data import ROOT,read,write,digest
from submit_campaign import cloud_lease
CANON=ROOT/'runs/selected65k-v2-b192-e04-r2'
RUN=ROOT/'runs/selected65k-v2-rotated-e02-04'
JOBS=['dlc19z22h7q4016k','dlc1lm9slngzahc4','dlcz7g4y326tr9zc']
GROUP='edge1210-s6-rotation-v1'
POOL=Path('/mnt/workspace/compute-pool')
FOREIGN=Path('/mnt/zhangt_workspace/dlc-infra/compute-pool')
def alias(x):
 if isinstance(x,str):return x.replace('/mnt/workspace/','/mnt/sjc_workspace/')
 if isinstance(x,list):return [alias(v) for v in x]
 if isinstance(x,dict):return {k:alias(v) for k,v in x.items()}
 return x
if __name__=='__main__':
 assert read(ROOT/'records/node-rotation/ready.json')['status']=='PASS'
 assert not (RUN/'start.json').exists()
 lease=cloud_lease(JOBS,43200)
 cfg=OmegaConf.load(CANON/'config/formal.yaml')
 cfg.callbacks.audit._target_='epoch_only_audit.EpochOnlyAudit'
 cfg.callbacks.audit.checkpoint_deadline=lease['checkpoint_deadline']
 cfg.trainer.resume_from_checkpoint=str(CANON/'train/checkpoint-872')
 configs=[]
 for name,translated in [('config-main',False),('config-zhangt',True)]:
  d=RUN/name;d.mkdir(parents=True,exist_ok=True)
  obj=OmegaConf.to_container(cfg,resolve=False)
  if translated:obj=alias(obj)
  OmegaConf.save(OmegaConf.create(obj),d/'formal.yaml');configs.append(d/'formal.yaml')
 write(RUN/'roster.json',read(CANON/'roster.json'))
 meta=read(CANON/'roster-accepted.json');meta.update(roster=str(RUN/'roster.json'),config_sha256=digest(configs[0]))
 write(RUN/'roster-accepted.json',meta)
 cluster=dict(mode='formal',job_ids=JOBS,pods=[j+'-master-0' for j in JOBS],canonical_run=str(CANON),
  config_dirs=['config-main','config-main','config-zhangt'],transport='rdma-host',gradient_schedule='staged',priority=-1100)
 write(RUN/'cluster.json',cluster)
 files=[ROOT/'code'/n for n in ['rotation_node.py','rotation_train.sh','rotation_environment.sh','adaptive_train_v2.py','epoch_only_audit.py','campaign_audit_v2.py','checkpoint_stage6.py','weighted_joint.py','weighted_data.py','environment.sh']]+configs+[RUN/'cluster.json',RUN/'roster-accepted.json']
 manifests=[]
 for rank,job in enumerate(JOBS):
  ident=f'{GROUP}-e02-04-r{rank}'
  pool=FOREIGN if rank==2 else POOL
  cmd=[str(pool/'bin/pool'),'submit','--id',ident,'--group',GROUP,'--priority','-1100','--exclusive','--gpus','16','--cpus','160','--mem-gb','1250','--cwd',str(ROOT),'--label','mode=production','--require-path',f'/dev/shm/edge1210-stage6-{job}-master-0','--require-status',str(RUN/'start.json')+'=PASS','--require-status',str(ROOT/'records/node-rotation/ready.json')+'=PASS','--env','STAGE5_TRANSPORT=rdma-host','--env','STAGE5_STAGED_ALLREDUCE=1','--env','PCCL_ALGO=Ring','--env','PCCL_PROTO=Simple','--timeout-seconds','43200','--stall-seconds','1800']
  for f in files:cmd+=['--code',str(f)]
  cmd+=['--','/bin/bash','-c','source "$1"\nexec "$PY" -B "$2" formal "$3" "$4"','rotation',str(ROOT/'code/rotation_environment.sh'),str(ROOT/'code/rotation_node.py'),str(RUN),str(rank)]
  if rank==2:cmd=alias(cmd)
  manifest=ROOT/'records/node-rotation'/f'submit-r{rank}.json'
  write(manifest,dict(pool=str(pool/'pools/main'),tasks=[dict(id=ident,argv=cmd)],receipt=alias(str(manifest.with_name(f'submitted-r{rank}.json'))) if rank==2 else str(manifest.with_name(f'submitted-r{rank}.json'))))
  manifests.append(str(manifest))
 write(ROOT/'records/node-rotation/prepared.json',dict(status='PREPARED',run=str(RUN),jobs=JOBS,manifests=manifests,lease=lease,from_step=872,through_epoch=4,original_schedule_preserved=True))
 print(json.dumps(dict(run=str(RUN),manifests=manifests)))
