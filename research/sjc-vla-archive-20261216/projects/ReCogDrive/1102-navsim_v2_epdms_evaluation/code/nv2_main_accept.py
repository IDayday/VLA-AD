from nv2_common import *
from nv2_main_assets import MAIN
import argparse
def main():
 setup('noncem_independent_acceptance');check_code();import numpy as np,pandas as pd
 from navsim.planning.script.run_pdm_score import calculate_individual_mapping_scores
 model=read(MAIN/'resources/MODEL.json');assert not model['CEM'] and model['library']=='D_C8_double';assert model['epoch']==2 and model['role']=='NATURAL_TUNE_MAIN'
 for key in ['weights','config','source_acceptance','body']:assert sha(model[key]['path'])==model[key]['sha256'],key
 choices=np.load(MAIN/'choices/formal/SCORES.npz');assert np.array_equal(choices['indices'],np.arange(115434));meta=read(ROOT/'resources/DATA.json');mapping={(a,b):[tuple(p) for p in pairs] for a,b,pairs in read(ROOT/'resources/NAVHARD_CASES.json')['mapping']};parts=[]
 for pop in ['TEST','TRAIN','TUNE','NAVHARD']:
  summary=read(MAIN/f'summary/{pop}/COMPLETE.json');assert summary['no_CEM'];expected_ids=sorted(c['index'] for c in read(ROOT/'resources/NAVHARD_CASES.json')['cases']) if pop=='NAVHARD' else sorted(meta['indices'][pop]);fixed=None;noise=[]
  for row in summary['rows']:
   assert sha(row['CSV']['path'])==row['CSV']['sha256'];df=pd.read_csv(row['CSV']['path'],float_precision='round_trip').sort_values('index');assert df['index'].tolist()==expected_ids and df['token'].nunique()==len(expected_ids);current=df['choice'].to_numpy();assert np.all((0<=current)&(current<=8))
   if fixed is None:fixed=current
   else:assert np.array_equal(fixed,current)
   if pop!='NAVHARD':assert np.array_equal(current,choices['choice'][expected_ids])
   ec=df['two_frame_extended_comfort'];weighted=5*df['time_to_collision_within_bound']+5*df['ego_progress']+2*df['lane_keeping']+2*df['history_comfort']+2*ec.fillna(0);formula=df[['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance']].prod(axis=1)*weighted/(14+2*ec.notna());assert abs(formula-df['score']).max()<1e-12
   if pop=='NAVHARD':value=float(calculate_individual_mapping_scores(df[['token','weight','score']],mapping)[0]['score']*100)
   else:value=float(df['score'].mean()*100)
   assert abs(value-row['ePDMS'])<1e-9;noise.append(value)
  assert abs(np.mean(noise)-summary['mean5']['MAIN_FRONT'])<1e-9;parts.append(dict(population=pop,scenes=len(expected_ids),Base=summary['mean5']['BASE'],non_CEM_front=float(np.mean(noise)),delta=summary['mean5']['delta'],formula_and_fixed_choice_verified=True))
 assert read(MAIN/'resources/REAL_GPU_GATE.json')['status']=='PASS_NV2_NON_CEM_RAW_REAL16';atomic(MAIN/'ACCEPTANCE.json',dict(status='PASS_NV2_NON_CEM_PRIMARY_FULL_SINGLE_AND_TWO_STAGE',time=stamp(),model=ref(MAIN/'resources/MODEL.json'),populations=parts,reporting_role='PAPER_MAIN_ELIGIBLE',no_CEM=True,training_memory_absent_at_inference=True),True);print('NON_CEM_FULL_ACCEPTANCE',parts,flush=True)

def release_oracle():
 check_code();assert read(MAIN/'ACCEPTANCE.json')['status']=='PASS_NV2_NON_CEM_PRIMARY_FULL_SINGLE_AND_TWO_STAGE';rows=read(ROOT/'resources/ORACLE_HOLD_FOR_MAIN.json')['rows'];released=[]
 for row in rows:
  owner=Path(row['owner']['path']);assert sha(owner)==row['owner']['sha256'];assert read(owner)['kind']=='NV2_NON_CEM_PRIMARY_EVALUATION_PRIORITY_HOLD';assert set(p.name for p in owner.parent.iterdir())=={'OWNER.json'};owner.unlink();owner.parent.rmdir();released.append(row['task'])
 atomic(ROOT/'resources/ORACLE_HOLD_FOR_MAIN_RELEASED.json',dict(status='NV2_NON_CEM_PRIMARY_COMPLETE_ORACLE_RESUMED',time=stamp(),released=released,historical_1581_holds_unchanged=True),True);print('ONLY_OWN_ORACLE_TASKS_RESUMED',len(released),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['accept','release_oracle'],default='accept',nargs='?');a=p.parse_args();main() if a.action=='accept' else release_oracle()
