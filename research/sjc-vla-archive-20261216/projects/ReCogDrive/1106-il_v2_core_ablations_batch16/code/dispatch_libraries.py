"""A finite, explicit dependency graph; no change to public scheduler or running work."""
from pathlib import Path
import json,subprocess,hashlib,copy,datetime
import numpy as np
R=Path(__file__).resolve().parents[1];POOL='/mnt/workspace/compute-pool/bin/pool'
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists();p.write_text(json.dumps(d,indent=2)+'\n')
def submit(ident,group,gpu,cpu,mem,priority,deps,argv,codes=()):
 cmd=[POOL,'submit','--id',ident,'--group',group,'--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority',str(priority),'--stall-seconds','1800']
 for dep in deps:cmd+=['--after',dep]
 for code in codes:cmd+=['--code',str(code)]
 d=json.loads(subprocess.check_output(cmd+['--']+list(map(str,argv)),text=True));write(R/'resources/tasks'/(ident+'.json'),d);return ident

def adopt_exact_K16(lib,path,source,baseline,slug):
 if lib['kind']!='A5_K' or lib['K']!=16 or baseline['dose'] not in [1.,1.5]:return None
 M=R.parent/'1102-repair_framework_consolidation_batch13/stage8_multi_experts/IL_v2/run_v1';label='L1' if baseline['dose']==1 else 'L15';oldpath=M/f'configs/K16_{label}_S{baseline["seed"]}.json'
 if not oldpath.exists():return None
 old=read(oldpath);expected=np.load(lib['artifact']['path'])['delta'];fb=read(old['feedback']);actual=np.load(fb['arrays']['delta'],mmap_mode='r')
 if actual.shape!=(115434,17,384) or not np.array_equal(actual[0],expected):return None
 for i in range(0,len(actual),256):
  if not np.all(actual[i:i+256]==expected[None]):return None
 for key in ['driver_conditions','native_head_source','seed','course','epochs','global_batch','learning_rate','reset_optimizer_at','teacher_count']:
  if old[key]!=source[key]:return None
 root=Path(old['workflow_root']);run=root/'runs'/old['name']/'formal';pred=root/'predictions'/old['name']/'formal'
 if not (run/'COMPLETE.json').exists() or not (pred/'COMPLETE.json').exists():return None
 assert not read(run/'COMPLETE.json')['engineering_only'];assert read(pred/'COMPLETE.json')['scenes']==115434
 for epoch in range(1,5):
  d=read(run/f'epoch{epoch}/COMPLETE.json');assert d['exposed']==32768 and d['calls']==3 and not d['engineering_only'];ranks=[read(run/f'epoch{epoch}/rank{j:02d}_FINAL.json') for j in range(16)];assert len({r['weights_sha256'] for r in ranks})==1
 cfg=copy.deepcopy(source);cfg.update(name=f'B16_NEW_{slug}_S{baseline["seed"]}',K=16,workflow_root=str(R/'workflow/NEW'),feedback=old['feedback'],behavior_teacher=old['behavior_teacher'],delta_path=old['delta_path'],source_baseline=ref(R/'resources/NEW_BASELINE.json'),ablation_library=ref(path),exact_prior_auxiliary_reuse=ref(oldpath));cfg.pop('engineering_recovery',None);cp=R/'configs/NEW'/(slug+'.json');write(cp,cfg)
 for category,folder in [('runs',run),('predictions',pred)]:
  dst=Path(cfg['workflow_root'])/category/cfg['name']/'formal';dst.parent.mkdir(parents=True,exist_ok=True);assert not dst.exists();dst.symlink_to(folder,target_is_directory=True)
 evidence=R/'resources/reuse'/(slug+'.json');write(evidence,dict(status='PASS_B16_EXACT_K16_PHYSICAL_AND_AUXILIARY_REUSE',library=ref(path),source_config=ref(oldpath),full_population_delta_exact=True,all_115434_scenes=True,head_and_input_identity_exact=True,all_four_native_direct3_epochs_verified=True,scorer_will_be_retrained_matched16_DDP=True))
 score=submit('b16_NEW_'+slug+'_scorer_v1','b16_NEW_libraries_v1',16,96,384,100,[],['{python}','-u','-B',R/'code/score_launch_v2.py','--config',cp],[R/'resources/TRAIN_BUILD.json',R/'code/score_ddp.py'])
 return dict(config=ref(cp),library=ref(path),reuse=ref(evidence),score_task=score)

def main():
 baseline=read(R/'resources/NEW_BASELINE.json');assert baseline['status']=='FROZEN_B16_NEW_K32_MAIN_CONFIGURATION';source=read(baseline['config']['path']);proof=read(R/'resources/NEW_LIBRARIES.json');assert len(proof['libraries'])==17;tasks=[];models=[];fcodes=[R/'frozen/feedback_v1'/f for f in ['b16_feedback_worker.py','b16_feedback_merge.py','b16_cross_kv.py']]+[R/'resources/TRAIN_BUILD.json'];tcodes=[R/'resources/TRAIN_BUILD.json',R/'code/score_ddp.py']
 for n,path in enumerate(proof['libraries']):
  lib=read(path);slug=f'n{n:02d}';prefix='b16_NEW_'+slug;group='b16_NEW_libraries_v1';base=R/'feedback/NEW'/lib['variant'];deps=[]
  cached=adopt_exact_K16(lib,path,source,baseline,slug)
  if cached:
   models.append(dict(slug=slug,variant=lib['variant'],kind=lib['kind'],K=lib['K'],dimension=lib['dimension'],construction_seed=lib['construction_seed'],**{k:v for k,v in cached.items() if k!='score_task'}));tasks.append(cached['score_task']);continue
  for pool in range(16):
   ident=prefix+f'_feedback_p{pool:02d}_v1';deps.append(submit(ident,group,16,160,512,115,[],['{python}','-u','-B',R/'code/feedback_job.py','pool','--library',path,'--pool',pool,'--world',1024],fcodes));tasks.append(ident)
  teacher=submit(prefix+'_teacher_v1',group,0,16,48,95,deps,['{python}','-u','-B',R/'code/prepare_teacher.py','--library',path]);tasks.append(teacher)
  official=submit(prefix+'_official_policy_gate_v1',group,0,8,48,90,deps,['{python}','-u','-B',R/'code/check_actual_policy_gate.py','--library',path],fcodes);tasks.append(official)
  merge=submit(prefix+'_merge_v1',group,0,32,128,95,[official],['{python}','-u','-B',R/'code/feedback_job.py','merge','--library',path],fcodes);tasks.append(merge)
  accepted=submit(prefix+'_source_accept_v1',group,0,8,48,90,[teacher,merge],['{python}','-u','-B',R/'code/accept_library.py','--library',path]);tasks.append(accepted)
  cfg=copy.deepcopy(source);cfg.update(name=f'B16_NEW_{slug}_S{baseline["seed"]}',K=lib['K'],workflow_root=str(R/'workflow/NEW'),feedback=str(base/f'K{lib["K"]}/merged/v1/L0/COMPLETE.json'),behavior_teacher=str(base/'teacher/COMPLETE.json'),delta_path=str(base/'teacher/delta.npy'),source_baseline=ref(R/'resources/NEW_BASELINE.json'),ablation_library=ref(path),initialization='same declared native IL G and zero noise adapter; native DrivoR F/H; no historical learned initialization');cfg.pop('engineering_recovery',None);cp=R/'configs/NEW'/(slug+'.json');write(cp,cfg);models.append(dict(slug=slug,variant=lib['variant'],kind=lib['kind'],K=lib['K'],dimension=lib['dimension'],construction_seed=lib['construction_seed'],config=ref(cp),library=ref(path)))
  train=submit(prefix+'_train_v1',group,16,96,384,100,[teacher],['{python}','-u','-B',R/'code/train_job.py','train','--config',cp],tcodes);predict=submit(prefix+'_predict_v1',group,16,96,384,105,[train],['{python}','-u','-B',R/'code/train_job.py','predict','--config',cp],tcodes);score=submit(prefix+'_scorer_v1',group,16,96,384,100,[predict,accepted],['{python}','-u','-B',R/'code/score_launch_v2.py','--config',cp],tcodes);tasks.extend([train,predict,score])
 write(R/'resources/LIBRARY_TASK_GRAPH.json',dict(status='SUBMITTED_B16_FINITE_K32_ONLY_GRAPH',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),models=models,tasks=tasks,public_queue=True,no_OLD_K8_branch=True));print('B16_FINITE_GRAPH_SUBMITTED',len(models),len(tasks),flush=True)
if __name__=='__main__':main()
