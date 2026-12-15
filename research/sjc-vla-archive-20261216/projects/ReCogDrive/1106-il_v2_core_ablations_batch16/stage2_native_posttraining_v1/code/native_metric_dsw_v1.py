"""Separate v2 process: score the two genuine updated-policy DSW plans."""
from native_common_v1 import *
import lzma,pickle
if __name__=='__main__':
    setup('DSW_metric','v2');import numpy as np,pandas as pd
    from nv2_common import scoring,sampling
    from nv2_fast_ec import aggregate
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
    from nv2_accept import formula
    sim,scorer,traffic=scoring();base=ROOT/'engineering/evaluation/DSW/S220/segment00/TUNE'
    cases=list((base/'generation/cases').glob('*/COMPLETE.json'));assert len(cases)==2;records=[]
    for p in cases:
        d=read(p);plans=np.load(d['array']['path']);assert plans.shape==(5,8,3) and np.isfinite(plans).all()
        cachepath=read(NV/f'results/TUNE/case{d["index"]:06d}/COMPLETE.json')['cache']
        with lzma.open(cachepath,'rb') as f:cache=pickle.load(f)
        for noise,plan in enumerate(plans):
            frame,states=pdm_score(cache,Trajectory(plan),sampling(),sim,scorer,traffic);r=frame.iloc[0].to_dict()
            r.update(token=d['token'],index=d['index'],noise=noise,valid=True,log_name=cache.log_name,frame_type=cache.scene_type,start_time=cache.timepoint.time_s,ego_simulated_states=states);records.append(r)
    df=pd.DataFrame(records);errors=[]
    for noise in range(5):
        x=df[df.noise==noise].copy();final=compute_final_scores(aggregate(infer_start_adjacent_mapping(x),x,sampling()))
        err=float(abs(formula(final)-final.score).max());assert err<1e-12 and np.isfinite(final.score).all();errors.append(err)
    save(ROOT/'acceptance/DSW_EVALUATION_V1.json',dict(status='PASS_NATIVE_UPDATED_POLICY_FIVE_NOISE_V2_DSW',scenes=2,plans=10,
      actual_new_checkpoint=True,official_formula_max_error=max(errors),engineering_subset_not_full_TUNE=True,
      actual_policy_EC_recomputed_on_supplied_subset=True,generation_receipts=[ref(p) for p in cases]))
    print('NATIVE_UPDATED_POLICY_V2_EVAL_DSW_PASS',flush=True)
