"""Independent original-IL extension of the NAVSIM v2 task, never an experiment batch."""
from nv2_common import *
IL=ROOT/'il_baseline';OLD=W/'1010-il_baseline';B1=W/'1016-rl_representation_analysis'

def environment(label):
 setup('original_IL/'+label)
 sys.path[:0]=[str(W/'1101-repair_selection_integration_batch11/frozen_code/r099'),str(W/'1031-latent_selection_bottleneck_batch10/frozen_code/r048'),str(S8/'frozen_code/r022'),str(B1/'code/upstream'),str(B1/'deps'),str(B1/'code')]
 import common;common.compatibility()

def seed(token,n):return int(hashlib.sha256(f'{token}|20261008|{n}'.encode()).hexdigest()[:8],16)

def population_cases(pop):
 if pop=='NAVHARD':return read(ROOT/'resources/NAVHARD_CASES.json')['cases']
 if pop=='TRAIN_SIDE':return sorted([*population_cases('TRAIN'),*population_cases('TUNE')],key=lambda r:r['global_index'])
 data=read(ROOT/'resources/DATA.json');return [dict(data['rows'][i],population=pop) for i in sorted(data['indices'][pop])]

def prediction_path(pop,case):return IL/'predictions'/pop/case['token']

def old_record(case,n,pop='TEST'):
 cohort='navtest' if pop=='TEST' else 'navtrain';p=OLD/f'results/official_il/{cohort}/S{n}/records/{case["token"]}.json';d=read(p);model=read(IL/'resources/MODEL.json')
 assert d['valid'] and d['token']==case['token'] and d['cohort']==cohort and d['seed_index']==n and d['seed']==seed(case['token'],n)
 assert d['checkpoint_sha256']==model['checkpoint']['sha256'] and d['inference_protocol_sha256']==model['old_protocol']['sha256']
 return d,p

def save_prediction(pop,case,plans,source,interface=None):
 import numpy as np
 folder=prediction_path(pop,case);folder.mkdir(parents=True,exist_ok=True);p=folder/'TRAJECTORIES.npz';assert not p.exists();q=p.with_suffix('.tmp')
 with q.open('wb') as f:np.savez(f,trajectories=np.asarray(plans,dtype=np.float32))
 os.replace(q,p);extra={}
 if interface is not None:
  ip=folder/'INTERFACE.npz'
  with ip.open('xb') as f:np.savez(f,**interface)
  extra['interface']=ref(ip)
 d=dict(status='COMPLETE_NV2_ORIGINAL_IL_PREDICTION',time=stamp(),population=pop,index=case.get('global_index',case.get('index')),token=case['token'],noises=list(range(5)),artifact=ref(p),source=source,model=ref(IL/'resources/MODEL.json'),original_unmodified_IL=True,**extra);atomic(folder/'COMPLETE.json',d,True);return d
