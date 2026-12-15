"""Audit supervision geometry and actual safety; no outcome-based data filtering."""
from native_common_v1 import *
import argparse,concurrent.futures,multiprocessing,pickle,lzma
def initialize():
    setup('synthetic_GT_audit/'+str(os.getpid()),'v2')
    from nv2_common import scoring,sampling
    global SIM,SCORER,TRAFFIC,SAMPLING
    SIM,SCORER,TRAFFIC=scoring();SAMPLING=sampling()
def one(row):
    import numpy as np,pandas as pd
    from navsim.common.dataclasses import Trajectory
    from navsim.common.enums import SceneFrameType
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
    folder=B13/'stage5_synthetic_rl/native_recipe/inputs/synthetic/cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]
    source=read(folder/'COMPLETE.json');proof=read(row['v2_cache_proof']['path'])
    with np.load(source['small']['path']) as z:gt=z['GT'].copy()
    with np.load(proof['GT_geometry']['path']) as z:reference=z['trajectory'].copy()
    error=float(abs(gt-reference).max());assert error<1e-5
    with lzma.open(row['v2_cache'],'rb') as f:cache=pickle.load(f)
    assert cache.scene_type==SceneFrameType.SYNTHETIC and cache.human_trajectory is None
    frame,states=pdm_score(cache,Trajectory(gt),SAMPLING,SIM,SCORER,TRAFFIC);record=frame.iloc[0].to_dict();record['two_frame_extended_comfort']=float('nan')
    score=float(compute_final_scores(pd.DataFrame([record])).score.iloc[0]*100)
    fields=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','time_to_collision_within_bound','ego_progress','history_comfort']
    return dict(sample_id=row['sample_id'],source_token=row['source_token'],coordinate_error=error,GT_ePDMS_isolated_SYNTHETIC=score,**{k:float(record[k]) for k in fields})
def main(workers):
    setup('synthetic_GT_audit_parent','v2');import numpy as np
    rows=read(ROOT/'manifests/DATA_V1.json')['synthetic'];result=[]
    with concurrent.futures.ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        for r in pool.map(one,rows):
            result.append(r)
            if len(result)%64==0:progress(len(result),len(rows),'native_SYN_GT_geometry_and_quality_audit')
    assert len(result)==8192
    stats=dict(mean_GT_ePDMS=float(np.mean([r['GT_ePDMS_isolated_SYNTHETIC'] for r in result])),GT_zero=sum(r['GT_ePDMS_isolated_SYNTHETIC']==0 for r in result),
        GT_NC_failures=sum(r['no_at_fault_collisions']==0 for r in result),GT_DAC_failures=sum(r['drivable_area_compliance']==0 for r in result),
        high_GT_ge90=sum(r['GT_ePDMS_isolated_SYNTHETIC']>=90 for r in result))
    save(ROOT/'acceptance/SYNTHETIC_GT_QUALITY_AUDIT_V1.json',dict(status='AUDITED_NATIVE_SYNTHETIC_GT_GEOMETRY_AND_BEHAVIOR',scenes=8192,
      statistics=stats,records=result,transplanted_GT_not_real_human_record=True,no_automatic_outcome_filter_or_new_training_group=True,
      if_supervision_poor_requires_explicit_interpretation_or_bounded_recipe_review=True))
    print('NATIVE_SYN_GT_QUALITY_AUDIT_COMPLETE',stats,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=32);main(p.parse_args().workers)
