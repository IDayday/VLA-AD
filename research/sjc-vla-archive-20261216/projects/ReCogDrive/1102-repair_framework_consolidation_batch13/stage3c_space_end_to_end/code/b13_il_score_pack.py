"""One training process per GPU, shared-node packing of fixed IL scorer configurations."""
from b13_common import *
import argparse
def main(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');configs=[]
 for k in ([a.K] if a.K else [7,8,9,10]):
  for label in ['L1','L15','L2']:configs.append(ROOT/f'configs/IL_v2/K{k}_{label}_S20261026.json')
 assert len(devices)>=len(configs);out=RUN/'workflow/score_packs/first_seed';out.mkdir(parents=True,exist_ok=True);children=[]
 for j,p in enumerate(configs):
  cfg=read(p);prediction=read(Path(cfg['workflow_root'])/'predictions'/cfg['name']/'formal/COMPLETE.json');assert prediction['scenes']==115434;log=(out/(cfg['name']+'.log')).open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_il_score.py'),'--config',str(p)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,cfg['name']))
 errors=[]
 for child,log,name in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(name=name,returncode=rc))
 assert not errors,errors
 marker=out/f'K{a.K}/COMPLETE.json' if a.K else out/'COMPLETE.json';status='COMPLETE_B13_IL_PER_K_THREE_SCORERS' if a.K else 'COMPLETE_B13_IL_FIRST_SEED_PACKED_SCORERS';atomic(marker,dict(status=status,time=stamp(),models=[c[2] for c in children],one_training_process_per_GPU=True),True)
def join():
 check_code();folder=RUN/'workflow/score_packs/first_seed';groups=[read(folder/f'K{k}/COMPLETE.json') for k in [7,8,9,10]];assert all(g['status']=='COMPLETE_B13_IL_PER_K_THREE_SCORERS' and len(g['models'])==3 for g in groups);models=[m for g in groups for m in g['models']];assert len(set(models))==12;atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_IL_FIRST_SEED_PACKED_SCORERS',time=stamp(),models=models,one_training_process_per_GPU=True,per_K_completion_streamed=True,all12_budget_unchanged=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--name',default='first_seed');p.add_argument('--K',type=int,default=0,choices=[0,7,8,9,10]);p.add_argument('--join',action='store_true');a=p.parse_args();join() if a.join else main(a)
