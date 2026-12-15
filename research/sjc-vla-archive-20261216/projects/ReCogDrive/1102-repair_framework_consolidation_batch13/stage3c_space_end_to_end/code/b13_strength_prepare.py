"""Same frozen curriculum and initialization for each dose. No search or old learned parent."""
from b13_common import *
import argparse
def prepare(a):
 check_code();decision=read(ROOT/'stage1_workflow/COURSE_SELECTION.json');course=decision['course'];dose=a.dose;value=2. if dose=='L2' else 1.5;b8=W/'1028-drivor_trajectory_selection_batch8'
 if dose=='L2':teacher=ROOT/'stage2_strength/preparation/L2/COMPLETE.json';trajectories=b8/'cache/candidates/D_C8_double/TRAJECTORIES.npy';components=b8/'analysis/true_feedback/D_C8_double/COMPONENTS.npy'
 else:
  teacher=ROOT/'stage2_strength/L15/merged/COMPLETE.json';proof=read(teacher);trajectories=Path(proof['trajectories']['path']);components=Path(proof['components']['path'])
 configurations=[]
 for seed in [20261026,20261027,20261028]:
  cfg=read(ROOT/f'configs/core/{course}_S{seed}.json');cfg.update(name=f'MAIN_{dose}_S{seed}',stage='S2',lambda_fixed=value,behavior_teacher=str(teacher),trajectory_path=str(trajectories),components_path=str(components),frozen_course_decision=ref(ROOT/'stage1_workflow/COURSE_SELECTION.json'));path=ROOT/f'configs/strength/{dose}_S{seed}.json';atomic(path,cfg,True);configurations.append(str(path))
 engineering=read(configurations[0]);engineering['name']='ENGINEERING_'+dose+'_REAL16';atomic(ROOT/f'configs/strength/{dose}_REAL16.json',engineering,True)
 pack=ROOT/f'configs/strength/{dose}_SCORER_PACK.json';atomic(pack,dict(configs=configurations),True);atomic(ROOT/f'stage2_strength/{dose}_MODELS.json',dict(status='READY_B13_FIXED_COURSE_DOSE_MODELS',time=stamp(),dose=value,course=course,configs=[ref(p) for p in configurations],scorer_pack=ref(pack),teacher=ref(teacher),no_synthetic=True,no_CEM=True),True)
 print('B13_STRENGTH_MODELS_PREPARED',dose,course,flush=True)
def gate(a):
 check_code();dose=a.dose;name='ENGINEERING_'+dose+'_REAL16';root=ROOT/f'stage1_workflow/runs/{name}/strength_gate'
 for epoch in range(1,5):
  d=read(root/f'epoch{epoch}/COMPLETE.json');assert d['engineering_only'];assert len({read(root/f'epoch{epoch}/rank{k:02d}_FINAL.json')['weights_sha256'] for k in range(16)})==1
 atomic(ROOT/f'stage2_strength/{dose}_REAL16_GATE.json',dict(status='PASS_B13_STRENGTH_DATA_REAL16',time=stamp(),dose=dose,actual_16_rank_updates=True,same_model_and_curriculum_code_as_S1=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','gate']);p.add_argument('--dose',choices=['L2','L15'],required=True);a=p.parse_args();prepare(a) if a.action=='prepare' else gate(a)
