"""Summarize fixed small-TRAIN fit without treating it as a policy result."""
from vp_common_v2 import *
import argparse
def main(exp):
    import numpy as np
    folder=ROOT/'engineering/minifit'/exp/'actual16_v1';proof=read(folder/'COMPLETE.json')
    assert proof['world']==16 and proof['scenes']==128 and proof['steps']==256 and proof['no_TUNE_or_TEST_used']
    curve=[]
    for step in [0,32,64,96,128,160,192,224,256]:
        records=[]
        for rank in range(16):records+=read(folder/f'rank{rank:02d}_step{step:04d}.json')['records']
        assert len(records)==128 and {r['index'] for r in records}==set(proof['indices'])
        row=dict(step=step,H=float(np.mean([x['H'] for x in records])),T=float(np.mean([x['T'] for x in records])))
        assert all(np.isfinite(row[k]) for k in ['H','T']);curve.append(row)
    save(ROOT/'analysis'/f'{exp}_MINIFIT_V1.json',dict(status='PASS_TRAIN_ONLY_SMALL_PANEL_FIT_DIAGNOSIS',experiment=exp,
         curve=curve,H_absorbed=1-curve[-1]['H']/curve[0]['H'],T_absorbed=1-curve[-1]['T']/curve[0]['T'],
         source=ref(folder/'COMPLETE.json'),no_generalization_or_population_performance_claim=True,
         finite_schedule_does_not_prove_best_achievable_fit=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);main(p.parse_args().experiment)
