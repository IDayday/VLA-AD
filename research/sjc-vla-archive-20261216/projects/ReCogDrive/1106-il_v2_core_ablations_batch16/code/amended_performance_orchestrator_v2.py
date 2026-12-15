"""DSW single-card smoke promotion, then public 16-card tasks; no node ownership changes."""
from pathlib import Path
import os,sys,time,json,subprocess,datetime,hashlib
R=Path(__file__).resolve().parents[1];CODE=R/'code';D=R/'deployment_amended_v1';P='/mnt/workspace/compute-pool/bin/pool'
NAMES=['A5_K1','A5_K4','A5_K8']
def read(p):return json.loads(Path(p).read_text())
def atomic(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x')as f:json.dump(d,f,indent=2);f.write('\n')
def submit(name):
 spec=R/'resources/raw_performance_specs'/(name+'.json');out=D/name;registry=R/'resources/amended_raw_tasks'/(name+'.json')
 if registry.exists():return
 gate=out/f'card00/DSW/{name}/COMPLETE.json';assert read(gate)['status']=='PASS_B13_RAW_DEPLOYMENT_DSW';rows=[];prefix='b16_amended_'+name.lower()
 files=['deployment_amended_v1.py','deployment_internal_runtime_v1.py','deployment_nav2_runtime_v1.py','native_nav2_common_v1.py']
 for scope,after in [('REAL16',[]),('formal',[prefix+'_real16_v1'])]:
  cmd=[P,'submit','--id',prefix+'_'+scope.lower()+'_v1','--group','b16_remaining_K_raw_v2','--gpus','16','--cpus','128','--mem-gb','256','--priority','99','--cwd',str(R.parent),'--require-status',str(gate)+'=PASS_B13_RAW_DEPLOYMENT_DSW']
  for parent in after:cmd+=['--after',parent]
  for fn in files:cmd+=['--code',str(CODE/fn)]
  cmd+=['--','{python}','-u','-B',str(CODE/'deployment_amended_v1.py'),'launch','--spec',str(spec),'--scope',scope];rows.append(read_json_command(cmd))
 cmd=[P,'submit','--id',prefix+'_audit_v1','--group','b16_remaining_K_raw_v2','--gpus','0','--cpus','16','--mem-gb','96','--priority','95','--after',prefix+'_formal_v1','--code',str(CODE/'deployment_amended_v1.py'),'--','{python}','-u','-B',str(CODE/'deployment_amended_v1.py'),'audit','--spec',str(spec)];rows.append(read_json_command(cmd));atomic(registry,dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),tasks=rows,spec=str(spec),DSW_receipt=str(gate)));print('PERFORMANCE_GRAPH_PROMOTED',name,flush=True)
def read_json_command(cmd):return json.loads(subprocess.run(cmd,check=True,text=True,capture_output=True).stdout)
def main():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0','DSW one-card scope required'
 while not(R/'deployment_amended_nav2_v2/OFFICIAL_NAV2_ACTUAL_K32/DSW128_ACCEPTANCE.json').exists():time.sleep(30)
 while True:
  pending=[]
  for name in NAMES:
   spec=R/'resources/raw_performance_specs'/(name+'.json');registry=R/'resources/amended_raw_tasks'/(name+'.json')
   if registry.exists():continue
   pending.append(name);s=read(spec);cfg=read(s['config']['path'])
   ready=R/'accepted/A7_OFFICIAL_NAV2_REFERENCE_V1.json'if s.get('official_nav2')else R/'accepted'/(cfg['name']+'.json')
   if name=='HISTORICAL_K8_FROZEN_V3':ready=R.parent/'1106-il_v2_expert_commonality_batch17/acceptance/CURRENT_DELIVERY.json'
   # The historical K8 acceptance is frozen independently; the local DSW pass
   # already exists, so no proxy-name lookup is needed.
   if name!='HISTORICAL_K8_FROZEN_V3'and not ready.exists():continue
   out=D/name;logdir=R/'logs/amended_raw_preparation';logdir.mkdir(parents=True,exist_ok=True)
   with(logdir/(name+'.log')).open('a')as log:
    if not(out/'PROTOCOL.json').exists():subprocess.run([sys.executable,'-u','-B',str(CODE/'deployment_amended_v1.py'),'prepare','--spec',str(spec)],stdout=log,stderr=subprocess.STDOUT,check=True)
    if not(out/f'card00/DSW/{name}/COMPLETE.json').exists():subprocess.run([sys.executable,'-u','-B',str(CODE/'deployment_amended_v1.py'),'worker','--spec',str(spec),'--scope','DSW','--card','0'],stdout=log,stderr=subprocess.STDOUT,check=True)
   submit(name)
  if not pending:print('ALL_AMENDED_PERFORMANCE_GRAPHS_SUBMITTED',flush=True);return
  time.sleep(30)
if __name__=='__main__':main()
