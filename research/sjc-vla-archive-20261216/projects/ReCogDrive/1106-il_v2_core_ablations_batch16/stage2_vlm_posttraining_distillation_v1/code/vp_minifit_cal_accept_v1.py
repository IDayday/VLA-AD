"""Matched fixed-TRAIN optimization probes; never ordinary or validation results."""
from vp_common_v2 import *
import argparse

def main(scope):
    import numpy as np
    folder=ROOT/'engineering/minifit/S234'/scope;proof=read(folder/'COMPLETE.json')
    assert proof['world']==16 and proof['scenes']==128 and proof['steps']==256 and proof['no_TUNE_or_TEST_used']
    baseline=read(ROOT/'analysis/S234_MINIFIT_V1.json');curve=[]
    for step in [0,32,64,96,128,160,192,224,256]:
        rows=[]
        for rank in range(16):rows+=read(folder/f'rank{rank:02d}_step{step:04d}.json')['records']
        assert len(rows)==128 and len(set(x['index'] for x in rows))==128 and set(x['index'] for x in rows)==set(proof['indices'])
        curve.append(dict(step=step,H=float(np.mean([x['H'] for x in rows])),T=float(np.mean([x['T'] for x in rows]))))
    assert max(abs(curve[0][key]-baseline['curve'][0][key]) for key in ['H','T'])<1e-8
    save(ROOT/'analysis'/f'H_OPTIMIZATION_{scope}.json',dict(status='PASS_MATCHED_TRAIN_ONLY_OPTIMIZATION_CALIBRATION',scope=scope,
        curve=curve,H_absorbed=1-curve[-1]['H']/curve[0]['H'],T_absorbed=1-curve[-1]['T']/curve[0]['T'],
        learning_rate_multiplier=proof['learning_rate_multiplier'],warmup_updates=proof['warmup_updates'],source=ref(folder/'COMPLETE.json'),
        original_recipe=ref(ROOT/'analysis/S234_MINIFIT_V1.json'),same_initial_H_T=True,same_fixed_128_TRAIN_and_256_updates=True,
        no_TUNE_or_TEST_used=True,no_formal_model_added=True,not_a_generalization_or_performance_score=True))
    print('MATCHED_H_OPTIMIZATION_CALIBRATION_ACCEPTED',scope,curve[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);main(p.parse_args().scope)
