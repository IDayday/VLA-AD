"""Full ordinary acceptance for a declared same-library conditional training seed."""
from s215_common_v1 import *
import argparse,inspect
sys.path.insert(0,str(B16/'code'))
import accept_one_ablation as original

def main(path):
 cfg=read(path);assert cfg['seed'] in [20261026,20261028] and cfg['S216_conditional_training_repeat']
 assert cfg['synthetic_use']=='library construction only' and cfg['real_only_A3_and_F_training']
 assert cfg['ablation_library']==read(B16/'configs/NEW/S216_REAL_PLUS_ENTERPRISE.json')['ablation_library']
 source=inspect.getsource(original.main)
 replacements={"cfg['seed']==base['seed']":"cfg['seed'] in [20261026,20261027,20261028]",
  "assert cfg['no_CEM'] and cfg['no_synthetic']":"assert cfg['no_CEM'] and cfg['synthetic_use']=='library construction only'"}
 for old,new in replacements.items():assert source.count(old)==1;source=source.replace(old,new)
 namespace=dict(original.__dict__);exec(source,namespace);namespace['main'](path)
 accepted=B16/'accepted'/(cfg['name']+'.json');d=read(accepted)
 save(ROOT/'S216_targeted_build/REPEATS'/f'S{cfg["seed"]}'/'ACCEPTANCE_V1.json',dict(
  status='PASS_S216_SAME_LIBRARY_FULL_CONDITIONAL_TRAINING_REPEAT',seed=cfg['seed'],config=ref(path),
  ordinary_acceptance=ref(accepted),population_metrics=d['population_metrics'],
  Oracle=d['Oracle'],main_TEST_delta=d['main_TEST_delta'],TEST_session_paired_95pct=d['TEST_session_paired_95pct'],
  same_feedback_and_teacher=True,new_independent_A_and_F_training=True,no_automatic_new_main=True))
 print('S216_CONDITIONAL_REPEAT_FULLY_ACCEPTED',cfg['seed'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);main(p.parse_args().config)
