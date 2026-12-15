"""Current IL candidate feedback under unchanged official v2 synthetic rules."""
from s215_common_v1 import *
import copy,lzma,pickle

def main():
    setup('synthetic_actual_feedback_DSW','metric');import numpy as np,pandas as pd
    from navsim.common.enums import SceneFrameType
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from nv2_common import scoring,sampling
    from nv2_fast_ec import aggregate
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
    assert read(ROOT/'resources/S216_FRAME_TYPE_POLICY_V1.json')['frame_type']=='SYNTHETIC'
    assert read(ROOT/'resources/SYNTHETIC_CURRENT_IL_DSW_ACCEPTANCE_V1.json')['actual_native_get_action_matched']
    records=[]
    fields=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound',
        'ego_progress','driving_direction_compliance','history_comfort']
    for kind in ['enterprise','SimScale']:
        folder=ROOT/'synthetic_il_engineering_v1'/kind;raw=read(folder/'COMPLETE.json');z=np.load(raw['arrays']['path'])
        evidence=read(ROOT/'synthetic_v2_metric_probe_v1'/kind/'COMPLETE.json')
        assert evidence['raw']==raw['proof']['raw_source']
        with lzma.open(evidence['cache']['path'],'rb') as f:cache=pickle.load(f)
        assert len(cache.observation.detections_tracks)==41 and len(cache.future_tracked_objects)==40
        cache.scene_type=SceneFrameType.SYNTHETIC;cache.human_trajectory=None
        simulator,scorer,traffic=scoring();components=np.empty((33,5,6),np.float64)
        scores=np.empty((33,5),np.float64);states=np.empty((33,5,41,11),np.float64)
        for k in range(33):
            for n in range(5):
                value,state=pdm_score(cache,Trajectory(z['G5_actual'][k,n]),sampling(),simulator,scorer,traffic)
                components[k,n]=[value.iloc[0][name] for name in fields];states[k,n]=state
                row=value.iloc[0].to_dict();row.update(token=raw['token'],log_name=cache.log_name,
                    frame_type=cache.scene_type,start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=state)
                f=pd.DataFrame([row]);scores[k,n]=compute_final_scores(aggregate(infer_start_adjacent_mapping(f),f,sampling()))['score'].iloc[0]
        assert np.isfinite(scores).all() and np.isfinite(components).all() and np.isfinite(states).all()
        assert components.min()>=0 and components.max()<=1 and scores.min()>=0 and scores.max()<=1
        offsets=np.arange(0,int(scorer._config.future_collision_horizon_window*10),3)
        last_start=scorer.proposal_sampling.num_poses-max(offsets)
        assert (last_start+max(offsets))*.1==4.
        target=folder/'TRUE_V2_COMPONENT_FEEDBACK.npz';np.savez(target,components=components,singleton_ePDMS=100*scores,states=states)
        record=dict(status='PASS_CURRENT_IL_ALL33_FIVE_NOISES_OFFICIAL_V2_SYNTHETIC_FEEDBACK_DSW',
            domain=kind,token=raw['token'],raw_IL=ref(folder/'COMPLETE.json'),cache_probe=ref(ROOT/'synthetic_v2_metric_probe_v1'/kind/'COMPLETE.json'),
            feedback=ref(target),head_order=fields,valid_heads=[True]*6,
            TTC_last_start_seconds=float(last_start*.1),TTC_last_observation_seconds=4.,
            same_exact_official_v2_TTC_definition_as_real=True,no_unobserved_future_or_fake_safe_TTC=True,
            provisional_five_second_audit_mask_superseded_by_actual_v2_window_gate=True,
            scene_type='SYNTHETIC',synthetic_human_reference=None,official_real_only_human_exemption_not_applied=True,
            Base_S0_engineering_singleton_ePDMS=float(100*scores[0,0]),
            zero_NC_labels=int((components[:,:,0]==0).sum()),zero_DAC_labels=int((components[:,:,1]==0).sum()),
            engineering_only=True,EC_missing_by_official_isolated_scene_rule=True,
            no_complete_population_score_or_GT_pair_claim=True)
        save(folder/'V2_FEEDBACK_ACCEPTANCE_V1.json',record);records.append(ref(folder/'V2_FEEDBACK_ACCEPTANCE_V1.json'))
        print('CURRENT_IL_OFFICIAL_SYNTHETIC_V2_FULL_COMPONENT_GATE',kind,record['Base_S0_engineering_singleton_ePDMS'],record['zero_NC_labels'],flush=True)
    save(ROOT/'resources/SYNTHETIC_CURRENT_IL_V2_FEEDBACK_DSW_ACCEPTANCE_V1.json',dict(
        status='PASS_BOTH_DOMAINS_CURRENT_IL_G5_SIX_COMPONENT_V2_FEEDBACK_DSW',records=records,
        no_old_RL_v1_proxy_scores_used=True,real_NAVSIM_evaluation_protocol_unchanged=True))

if __name__=='__main__':main()
