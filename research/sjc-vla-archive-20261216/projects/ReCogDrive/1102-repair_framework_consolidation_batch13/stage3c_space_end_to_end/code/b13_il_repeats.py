"""Dispatch only the predeclared TUNE shortlist; do not use TEST to start repeat configurations."""
from b13_common import *
import argparse
def paths():
 selection=read(RUN/'workflow/SHORTLIST.json');configs=[]
 for row in selection['models']:
  label='L1' if row['dose']==1. else 'L15' if row['dose']==1.5 else 'L2'
  for seed in [20261027,20261028]:configs.append(ROOT/f'configs/IL_v2/K{row["K"]}_{label}_S{seed}.json')
 return configs
def dispatch():
 check_code();scripts=Path(__file__).parent;tasks=[];needs=[]
 for p in paths():
  cfg=read(p);k=cfg['K'];label='L1' if cfg['lambda_fixed']==1. else 'L15' if cfg['lambda_fixed']==1.5 else 'L2';s=cfg['seed'];name=cfg['name'];wf=RUN/'workflow';tasks.append(submit(f'b13_r044_IL_K{k}_{label}_S{s}_A',scripts/'b13_v1_launch.py',['launch','--config',p],gpu=16,cpu=80,needs=[need(wf/'REAL16_GATE.json','PASS_B13_IL_AUXILIARY_REAL16')],priority=23));tasks.append(submit(f'b13_r044_IL_K{k}_{label}_S{s}_prediction',scripts/'b13_v1_prediction.py',['pool','--config',p],gpu=16,cpu=80,needs=[need(wf/f'runs/{name}/formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=24));needs.append(need(wf/f'predictions/{name}/formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
 tasks.append(submit('b13_r044_IL_repeat_packed_FH',scripts/'b13_il_repeats.py',['score_pack'],gpu=6,cpu=48,needs=needs,priority=22));tasks.append(submit('b13_r044_IL_repeat_final_acceptance',scripts/'b13_il_accept.py',['final'],cpu=40,needs=[need(RUN/'workflow/score_packs/repeats/COMPLETE.json','COMPLETE_B13_IL_REPEAT_PACKED_SCORERS')],priority=20));atomic(ROOT/'resources/submissions/r044.json',dict(time=stamp(),tasks=tasks,scope='TUNE-only shortlisted2or3 configurations, twoadditionalfreshseeds, same source main recipe. TEST not used to start configurations; all12firstseedTESTresultsretained'),True)
def score_pack():
 check_code();configs=paths();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)>=len(configs);folder=RUN/'workflow/score_packs/repeats';folder.mkdir(parents=True,exist_ok=True);children=[]
 for j,p in enumerate(configs):
  cfg=read(p);log=(folder/(cfg['name']+'.log')).open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_il_score.py'),'--config',str(p)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,cfg['name']))
 errors=[]
 for child,log,name in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(name=name,returncode=rc))
 assert not errors,errors
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_IL_REPEAT_PACKED_SCORERS',time=stamp(),models=[c[2] for c in children],one_training_per_GPU=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['dispatch','score_pack']);a=p.parse_args();dispatch() if a.action=='dispatch' else score_pack()
