"""DSW CPU-only protocol probe of synthetic ancestry/type and actual v2 support.

Both official scene-type branches are preserved for diagnosis. This does not
choose training labels, run IL inference, qualify a GT repair endpoint, or
invent unavailable data. No shared evaluator/source file is edited.
"""
from s215_common_v1 import *
from s216_source_audit_v1 import CompatibleUnpickler
import copy,io,lzma,pickle

def probe(kind,row):
    import numpy as np
    from navsim.common.dataclasses import Scene,SensorConfig
    from navsim.common.enums import SceneFrameType
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    from navsim.evaluate.pdm_score import pdm_score
    from nv2_common import sampling,scoring
    raw=row.get('output_pkl',row.get('raw_path'))
    frames=CompatibleUnpickler(io.BytesIO(Path(raw).read_bytes())).load()
    frames=[dict(f,lidar_path=f.get('lidar_path') or '') for f in frames]
    sensor=Path('/mnt/data/navsim/generator_sensor_blobs') if kind=='enterprise' else Path(row['sensor_root'])
    scene=Scene.from_scene_dict_list(frames,sensor,4,len(frames)-4,SensorConfig.build_no_sensors())
    scenario=NavSimScenario(scene,os.environ['NUPLAN_MAPS_ROOT'],os.environ['NUPLAN_MAP_VERSION'])
    folder=ROOT/'synthetic_v2_metric_probe_v1'/kind;folder.mkdir(parents=True,exist_ok=False)
    processor=MetricCacheProcessor(str(folder/'metric_cache'),True,sampling());cache=processor.compute_metric_cache(scenario)
    p=folder/'ORIGINAL_NATIVE_CACHE.pkl.xz';p.write_bytes(lzma.compress(pickle.dumps(cache,protocol=pickle.HIGHEST_PROTOCOL)))
    gt=scene.get_future_trajectory(8);assert gt.poses.shape==(8,3)
    assert np.isfinite(gt.poses).all();rows=[]
    for name,frame_type in [('automatic_ORIGINAL',SceneFrameType.ORIGINAL),('metadata_SYNTHETIC',SceneFrameType.SYNTHETIC)]:
        current=copy.deepcopy(cache);current.scene_type=frame_type
        simulator,scorer,traffic=scoring();value,states=pdm_score(current,gt,sampling(),simulator,scorer,traffic)
        fields=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound',
            'ego_progress','driving_direction_compliance','history_comfort']
        labels={k:float(value.iloc[0][k]) for k in fields};assert np.isfinite(list(labels.values())).all()
        assert all(0<=v<=1 for v in labels.values()) and np.isfinite(states).all()
        future_steps=np.arange(0,int(scorer._config.future_collision_horizon_window*10),3)
        last_start=scorer.proposal_sampling.num_poses-int(max(future_steps))
        rows.append(dict(branch=name,official_frame_type=str(frame_type),GT_geometry_only_for_engineering=True,
            actual_six_components=labels,states_shape=list(states.shape),
            TTC_last_start_seconds=float(last_start*.1),TTC_max_lookahead_seconds=float(max(future_steps)*.1),
            TTC_last_queried_observation_seconds=float((last_start+max(future_steps))*.1),
            observed_future_track_steps=len(cache.future_tracked_objects),
            human_penalty_filter_enabled_config=scorer._config.human_penalty_filter,
            human_filter_applied_by_official_code=frame_type==SceneFrameType.ORIGINAL))
    save(folder/'COMPLETE.json',dict(status='PASS_DSW_SYNTHETIC_OFFICIAL_V2_PROTOCOL_PROBE',
        kind=kind,raw=ref(raw),token=scenario.token,token_length=len(scenario.token),
        automatic_cache_scene_type=str(cache.scene_type),human_reference_present=cache.human_trajectory is not None,
        cache=ref(p),rows=rows,engineering_only=True,not_IL_model_feedback_or_GT_optimized_pair=True,
        no_training_label_policy_selected=True,metric_source=ref(V2/'navsim/evaluate/pdm_score.py'),
        TTC_source=ref(V2/'navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py')))
    print('SYNTHETIC_V2_ACTUAL_PROTOCOL_PROBE_PASS',kind,json.dumps(rows),flush=True)

def main():
    setup('synthetic_metric_probe_v1','metric')
    enterprise=read(ROOT/'S216_targeted_build/audit/DSW/COMPLETE.json')['records']
    e=next(r for r in enterprise if r['legal_TRAIN_ancestry'] and r['plausible_full_v2_support'])
    sim=read(ROOT/'S217_score_aux/audit/DSW/COMPLETE.json')['records'][0]
    probe('enterprise',e);probe('SimScale',sim)

if __name__=='__main__':main()
