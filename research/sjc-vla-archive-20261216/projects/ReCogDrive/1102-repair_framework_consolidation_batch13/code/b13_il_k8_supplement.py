"""User-requested K8/L1 training repeats; preserve the frozen TUNE-only main decision."""
from b13_common import *
import argparse
WF=RUN/'workflow'
SOURCE=ROOT/'frozen_code/r043'
SEEDS=[20261026,20261027,20261028]
def config(seed):return ROOT/f'configs/IL_v2/K8_L1_S{seed}.json'
def check_exact_source():
 for path,digest in read(ROOT/'resources/K8_L1_SUPPLEMENT_EXACT_SOURCE.json')['code_dependencies'].items():assert sha(path)==digest,path

def score_pack():
 check_code();check_exact_source();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)>=2;out=WF/'score_packs/K8_L1_user_repeats';out.mkdir(parents=True,exist_ok=True);children=[]
 for device,seed in zip(devices,SEEDS[1:]):
  cfg=read(config(seed));assert read(WF/'predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==115434;log=(out/(cfg['name']+'.log')).open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(SOURCE/'b13_il_score.py'),'--config',str(config(seed))],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,seed))
 errors=[]
 for child,log,seed in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(seed=seed,returncode=rc))
 assert not errors,errors;atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_IL_K8_L1_TWO_FRESH_SCORERS',time=stamp(),seeds=SEEDS[1:],same_exact_frozen_score_code=str(SOURCE/'b13_il_score.py'),one_training_per_GPU=True),True)

def accept():
 check_code();check_exact_source();import numpy as np
 sys.path.insert(0,str(SOURCE))
 from b13_il_accept import check_model
 models=[check_model(read(config(s))) for s in SEEDS];statistics={}
 for pop in ['TRAIN','TUNE','TEST']:
  rows=[next(r for r in m['rows'] if r['main'] and r['population']==pop) for m in models];scores=np.array([r['ePDMS'] for r in rows]);statistics[pop]=dict(mean=float(scores.mean()),training_seed_SD=float(scores.std(ddof=1)),values=scores.tolist(),Base_ePDMS=rows[0]['Base_ePDMS'],delta=float(scores.mean()-rows[0]['Base_ePDMS']))
 main=read(WF/'MAIN_SELECTION.json');out=dict(status='PASS_B13_IL_K8_L1_THREE_SEED_FULL_EVALUATION',time=stamp(),K=8,dose=1.,seeds=SEEDS,models=models,statistics=statistics,uses_TEST_for_selection=False,requested_by_user_before_front_ablations=True,frozen_main=ref(WF/'MAIN_SELECTION.json'),TUNE_mean_minus_frozen_main=statistics['TUNE']['mean']-main['statistics']['TUNE']['mean'],does_not_automatically_change_frozen_main=True,all_recomputed_from_complete_actual_policy_EC=True);atomic(WF/'SUPPLEMENT_K8_L1_ACCEPTANCE.json',out,True);print('IL_K8_L1_THREE_SEEDS_ACCEPTED',json.dumps(statistics),flush=True)

def dispatch():
 check_code();check_exact_source();code=Path(__file__).resolve();tasks=[];required=[]
 for seed in SEEDS[1:]:
  cfg=read(config(seed));assert cfg['K']==8 and cfg['lambda_fixed']==1. and cfg['seed']==seed and cfg['course']=='DIRECT3';name=cfg['name'];tasks.append(submit(f'b13_r075_IL_K8_L1_S{seed}_A',SOURCE/'b13_v1_launch.py',['launch','--config',config(seed)],gpu=16,cpu=80,needs=[need(WF/'REAL16_GATE.json','PASS_B13_IL_AUXILIARY_REAL16')],priority=18));tasks.append(submit(f'b13_r075_IL_K8_L1_S{seed}_prediction',SOURCE/'b13_v1_prediction.py',['pool','--config',config(seed)],gpu=16,cpu=80,needs=[need(WF/'runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=19));required.append(need(WF/'predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
 tasks.append(submit('b13_r075_IL_K8_L1_two_seed_FH',code,['score_pack'],gpu=2,cpu=24,needs=required,priority=20));tasks.append(submit('b13_r075_IL_K8_L1_full_acceptance',code,['accept'],cpu=32,needs=[need(WF/'score_packs/K8_L1_user_repeats/COMPLETE.json','COMPLETE_B13_IL_K8_L1_TWO_FRESH_SCORERS')],priority=16));atomic(ROOT/'resources/submissions/r075_IL_K8_L1_repeats.json',dict(time=stamp(),tasks=tasks,scope='Explicit user supplementary K8/L1 twofreshseeds before front E2E; exact original r043 train/predict/score implementation, existing teacher/cache reused.'),True);print('IL_K8_SUPPLEMENT_SUBMITTED',len(tasks),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['score_pack','accept','dispatch']);a=p.parse_args();{'score_pack':score_pack,'accept':accept,'dispatch':dispatch}[a.action]()
