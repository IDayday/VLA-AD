"""Physical A3-versus-G5 S0 fidelity, read-only and independent of score labels."""
from pathlib import Path
import json
import numpy as np


def read(p): return json.loads(Path(p).read_text())


def analyze(feedback_path, prediction_receipt, policy_records):
    feedback=read(feedback_path); prediction=read(prediction_receipt)
    pack=np.load(prediction['result']['path']); predicted=pack['trajectories']; indices=pack['indices']
    assert np.array_equal(indices,np.arange(115434)) and predicted.shape==(115434,33,8,3)
    actual=np.load(feedback['arrays']['trajectories'],mmap_mode='r')
    assert actual.shape==(115434,33,5,8,3)
    output={}
    for pop,receipt in policy_records.items():
        z=np.load(read(receipt)['result']['path']);ids=z['indices'];choice=z['choice']
        sums=np.zeros(6,np.float64)
        for start in range(0,len(ids),128):
            ii=ids[start:start+128];chosen=choice[start:start+128]
            p=np.asarray(predicted[ii],np.float64);g=np.asarray(actual[ii,:,0],np.float64)
            assert np.isfinite(p).all() and np.isfinite(g).all()
            xy=np.linalg.norm(p[...,:2]-g[...,:2],axis=-1).mean(-1)
            endpoint=np.linalg.norm(p[...,-1,:2]-g[...,-1,:2],axis=-1)
            heading=np.abs(np.arctan2(np.sin(p[...,2]-g[...,2]),np.cos(p[...,2]-g[...,2]))).mean(-1)
            dx=(p[:,1:,:,:2]-p[:,:1,:,:2])-(g[:,1:,:,:2]-g[:,:1,:,:2])
            delta_error=np.linalg.norm(dx,axis=-1).mean((1,2))
            sums+=np.array([xy.mean(1).sum(),endpoint.mean(1).sum(),heading.mean(1).sum(),
                delta_error.sum(),xy[:,0].sum(),xy[np.arange(len(ii)),chosen].sum()])
        values=sums/len(ids)
        output[pop]=dict(scenes=len(ids),all_candidates_ADE_m=float(values[0]),all_candidates_FDE_m=float(values[1]),
            all_candidates_wrapped_heading_MAE_rad=float(values[2]),intervention_xy_change_error_m=float(values[3]),
            Base_branch_ADE_m=float(values[4]),chosen_branch_ADE_m=float(values[5]),
            action_noise='same fixed S0 as auxiliary prediction and actual candidate cache',
            coordinate_units='ego physical x/y metres; circular heading radians; head.denorm_odo in both routes',
            not_a_quality_or_Oracle_score=True,score_impact_not_identified_from_error_alone=True,
            source_feedback=str(feedback_path),source_prediction=str(prediction_receipt),source_policy=str(receipt))
    return output
