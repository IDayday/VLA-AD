"""Stage 3 adapter based on code/native_eval.py. Expose one scene context for the entire search."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from event_motion import actor_pose
from geometry import NAV, Scene as SourceScene, angle_difference, save_json
from prepare_inputs import TASK
from recorded_route import straight_roadblock
import score_edited


class NativeVerifier:
    def __init__(self, cache):
        score_edited.TASK=TASK
        score_edited.actor_pose=actor_pose
        self.map_root=score_edited.setup()
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from navsim.common.dataclasses import Scene, SensorConfig, Trajectory
        from navsim.evaluate.pdm_score import pdm_score
        from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
        from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
        from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer,PDMScorerConfig
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
        from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents

        self.sampling=TrajectorySampling(num_poses=40,interval_length=.1)
        self.scenario=NavSimScenario
        self.scene=Scene
        self.sensors=SensorConfig.build_no_sensors()
        self.simulator=PDMSimulator(self.sampling)
        self.processor=MetricCacheProcessor(cache,True,self.sampling)
        self.trajectory=Trajectory
        self.scorer=PDMScorer
        self.scoring_config=PDMScorerConfig(human_penalty_filter=False)
        self.score=pdm_score
        self.traffic=LogReplayTrafficAgents(self.sampling)

    def context(self,case):
        source=SourceScene(case['log'],case['index'])
        inferred=None
        if not source.origin.get('roadblock_ids'):
            roadblock=case.get('inferred_roadblock')
            if case.get('origin')!='nuplan_train_raw' or not roadblock or roadblock!=straight_roadblock(source):
                raise ValueError('source_route_missing')
            inferred=roadblock
        replaced={actor['recorded_track_id'] for actor in case['actors'] if 'recorded_track_id' in actor}
        if replaced:
            load_background=source.background

            def retained_background(times):
                return {key:value for key,value in load_background(times).items() if key not in replaced}

            source.background=retained_background
        conflict=score_edited.background_conflict(source,case) if case["actors"] and not case.get("reused_geometry") else None
        if conflict:
            raise ValueError('replayed_traffic_hits_edit')
        frames,tokens=score_edited.with_inserted(source,case)
        if replaced:
            for frame in frames:
                ann=frame['anns']
                kept=np.asarray([key not in replaced for key in ann['track_tokens']],dtype=bool)
                for field in ('gt_boxes','gt_velocity_3d','gt_names'):
                    ann[field]=ann[field][kept]
                for field in ('instance_tokens','track_tokens'):
                    ann[field]=[key for key,keep in zip(ann[field],kept,strict=True) if keep]
        # The stable episode ID keeps caches separate across categories and source windows.
        frames[3]['token']=case['sample_id'] if case['actors'] else case['token']
        if inferred is not None:
            frames[3]['roadblock_ids']=[inferred]
        scene=self.scene.from_scene_dict_list(frames,NAV/'trainval_sensor_blobs/trainval',4,13,self.sensors)
        edit=self.scenario(scene,map_root=str(self.map_root),map_version='nuplan-maps-v1.0')
        cache=self.processor.compute_metric_cache(edit)
        tracks={p.track_token for p in cache.current_tracked_objects[0].tracked_objects}
        if not set(tokens)<=tracks:
            raise ValueError(f'Inserted objects missing from {case["sample_id"]} score cache')

        def metrics(poses):
            traj=self.trajectory(np.asarray(poses)[1:41],self.sampling)
            table,states=self.score(cache,traj,self.sampling,self.simulator,
                                    self.scorer(self.sampling,self.scoring_config),self.traffic)
            if not np.isfinite(states).all():
                raise ValueError('Non-finite simulator state')
            return {k:float(v) for k,v in table.iloc[0].to_dict().items() if np.isscalar(v) and np.isfinite(v)}

        reference=np.array([[s.rear_axle.x,s.rear_axle.y,s.rear_axle.heading]
                            for s in cache.trajectory.get_sampled_trajectory()])
        reference=np.c_[source.local_xy(reference[:,:2]),angle_difference(reference[:,2],source.yaw)]
        return reference,metrics
