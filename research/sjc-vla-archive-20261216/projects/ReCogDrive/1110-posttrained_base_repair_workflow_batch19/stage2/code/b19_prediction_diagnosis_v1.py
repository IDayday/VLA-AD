"""Read-only full-population A3/G5 error, including relative repair response."""
from b19_common import *
import argparse

def main(branch):
    import numpy as np
    root=branch_root(branch);cfg=read(ROOT/f'configs/{branch}_K32_L1_S20261027.json')
    prediction=read(root/'workflow/predictions'/cfg['name']/'formal/COMPLETE.json')
    assert not prediction['engineering_only'] and prediction['scenes']==115434
    packed=np.load(prediction['result']['path']);assert np.array_equal(packed['indices'],np.arange(115434))
    pred=packed['trajectories'];assert pred.shape==(115434,33,8,3)
    feedback=read(cfg['feedback']);truth=np.load(feedback['arrays']['trajectories'],mmap_mode='r');assert truth.shape==(115434,33,5,8,3)
    meta=read(NV/'resources/DATA.json');rows=[]
    for pop in ['TRAIN','TUNE','TEST']:
        ids=np.array(meta['indices'][pop]);totals=np.zeros(3,np.float64);sizes=np.zeros(3,np.int64)
        for j in range(0,len(ids),512):
            take=ids[j:j+512];p=pred[take,...,:2].astype(np.float64);t=truth[take,:,0,:,:2].astype(np.float64)
            absolute=p-t;dp=p[:,1:]-p[:,0,None];dt=t[:,1:]-t[:,0,None];response=dp-dt
            for k,v in enumerate([absolute,response,dt]):totals[k]+=np.square(v).sum();sizes[k]+=v.size
        rms=np.sqrt(totals/sizes)
        rows.append(dict(population=pop,scenes=len(ids),absolute_xy_RMSE_m=float(rms[0]),
             repair_response_xy_RMSE_m=float(rms[1]),true_repair_response_RMS_m=float(rms[2]),
             response_error_to_signal=float(rms[1]/rms[2]) if rms[2]>1e-12 else None))
    save(root/'acceptance/A3_BEHAVIOR_DIAGNOSIS_V1.json',dict(status='COMPLETE_B19_FULL_A3_BEHAVIOR_DIAGNOSIS',
         branch=branch,seed=20261027,rows=rows,prediction=ref(root/'workflow/predictions'/cfg['name']/'formal/COMPLETE.json'),
         feedback=ref(cfg['feedback']),noise='S0 only, same fixed input probe',all_33_candidates=True,
         response='candidate minus Base trajectory in the same scene; k=1..32',
         no_new_training_or_evaluation_generation=True,not_a_PDMS_or_ranking_quality_guarantee=True))
    print('B19_FULL_BEHAVIOR_DIAGNOSIS',branch,json.dumps(rows[-1]),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
