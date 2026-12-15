"""Actual official v2 SYNTHETIC endpoint scoring, no human-rule exemption or fake EC."""
from s215_common_v1 import *
import lzma,pickle

def initialize():
    setup('S216_pair_metric/'+str(os.getpid()),'metric')
    from nv2_common import scoring
    global SIM,SCORER,TRAFFIC
    SIM,SCORER,TRAFFIC = scoring()

def score(job):
    import numpy as np,pandas as pd
    from navsim.common.dataclasses import Trajectory
    from navsim.common.enums import SceneFrameType
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
    from nv2_common import sampling
    from nv2_fast_ec import aggregate
    case = job['case'];proof=read(case['cache']['path'])
    with lzma.open(proof['cache']['path'],'rb') as f:
        cache=pickle.load(f)
    assert cache.scene_type == SceneFrameType.SYNTHETIC and cache.human_trajectory is None
    rows=[]
    for record in job['records']:
        frame,states=pdm_score(cache,Trajectory(np.asarray(record['trajectory'])),sampling(),SIM,SCORER,TRAFFIC)
        row=frame.iloc[0].to_dict()
        row.update(token=case['token'],log_name=cache.log_name,frame_type=cache.scene_type,
            start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states)
        single=pd.DataFrame([row])
        value=100*float(compute_final_scores(aggregate(infer_start_adjacent_mapping(single),single,sampling()))['score'].iloc[0])
        base=case['baseline_ePDMS_per_noise'][record['noise']]
        assert np.isfinite(value)
        rows.append(dict(arm=record['arm'],noise=record['noise'],synthetic_singleton_ePDMS=value,
            gain_against_current_IL_Base=value-base,selection_objective=value,
            components={key:float(row[key]) for key in ['no_at_fault_collisions','drivable_area_compliance',
                'time_to_collision_within_bound','ego_progress','driving_direction_compliance','history_comfort']},
            SYNTHETIC=True,no_original_only_human_exemption=True,
            isolated_scene_no_EC_by_official_validity=True,
            not_real_conditional_population_marginal=True))
    return rows
