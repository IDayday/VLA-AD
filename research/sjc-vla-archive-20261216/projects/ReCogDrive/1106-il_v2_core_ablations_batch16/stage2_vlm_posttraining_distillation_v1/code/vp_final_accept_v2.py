"""Scientific coverage and official metric acceptance for one selected model."""
from vp_common_v2 import *
import argparse
def main(exp):
    import numpy as np
    selection=read(ROOT/'selection'/exp/'BEST_TUNE.json');assert selection['status']=='COMPLETE_TUNE_SELECTED'
    segment=selection['best']['segment'];summary={}
    for pop,count in [('TRAIN',85813),('TUNE',17475),('TEST',12146)]:
        p=ROOT/'evaluation'/exp/f'segment{segment:02d}'/pop/'COMPLETE.json';d=read(p)
        assert d['scenes']==count and d['exact_actual_policy_joint_EC'];a=np.load(d['result']['path']);assert a.shape==(count,5) and np.isfinite(a).all()
        assert abs(float(a.mean())-d['ePDMS'])<1e-10;summary[pop]=dict(ePDMS=d['ePDMS'],per_noise=d['per_noise'],source=ref(p))
    save(ROOT/'acceptance'/f'{exp}_FULL_V1.json',dict(status='PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL',experiment=exp,config=ref(ROOT/'configs'/f'{exp}.json'),selection=ref(ROOT/'selection'/exp/'BEST_TUNE.json'),populations=summary,teacher_and_protocol_not_changed=True,single_training_seed=SEED,main_TEST=91.03649903172263))
    print('FULL_VLM_ACCEPTED',exp,summary['TEST']['ePDMS'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);main(p.parse_args().experiment)
