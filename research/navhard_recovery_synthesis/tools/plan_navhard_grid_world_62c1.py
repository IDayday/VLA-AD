"""Native PDM recovery per calibrated TRAIN snapshot; component-only diagnosis."""
import argparse
import json
from pathlib import Path
import numpy as np
from joint_snapshot_scoring import SAMPLING,build_context,evaluate_candidate,custom_safe_recovery_gate
from navsim.evaluate.pdm_score import get_trajectory_as_array
from pdm_grid_pilot import PDMClosedPlanner,BatchIDMPolicy,SPEED,LATERAL
from qualify_joint_traffic import checks
from worldengine_geometry import relative_poses

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    source=ROOT/'operations/navhard_grid_world_62c1_20261126/results'
    summary=json.loads((source/'summary.json').read_text())
    assert summary['status']=='component_worlds_only' and not summary['test_data_used']
    a.out.mkdir(parents=True,exist_ok=False);records={}
    for name in ('zero','minus_0p5'):
        src=source/name;world,scenario,processor,cache=build_context(src/'worlds.json',src/'takeover_world.pkl')
        assert world.step==40
        prefix=json.loads((src/'worlds.json').read_text())['branches']['route_follow']['world'][:41]
        prefix_checks=checks(prefix,scenario.map_api,world.initial,getattr(world,'traffic_controls',None))
        inputs,initialization=processor._get_planner_inputs(scenario)
        planner=PDMClosedPlanner(SAMPLING,SAMPLING,BatchIDMPolicy(15.,SPEED,1.,1.5,1.5,3.),LATERAL[1:],100.)
        planner.initialize(initialization);trajectory=planner.compute_planner_trajectory(inputs)
        assert trajectory.start_time.time_us<=world.ego.time_point.time_us and trajectory.end_time.time_us>=world.ego.time_point.time_us+4_000_000
        absolute=get_trajectory_as_array(trajectory,SAMPLING,world.ego.time_point)
        assert absolute.shape==(41,11) and np.isfinite(absolute).all()
        local=relative_poses(absolute[5:41:5,:3],world.ego.rear_axle)
        metrics,physical,world_future=evaluate_candidate(world,cache,local)
        assert world_future[0]==prefix[-1]
        future_checks=checks(world_future,scenario.map_api,world.initial,getattr(world,'traffic_controls',None))
        gate=custom_safe_recovery_gate(metrics,future_checks)
        np.savez_compressed(a.out/f'{name}.npz',pdm_local_2hz=local,executed_10hz=physical)
        (a.out/f'{name}_world.json').write_text(json.dumps(prefix[:-1]+world_future,allow_nan=False)+'\n')
        records[name]={'worlds':str(src/'worlds.json'),'checkpoint':str(src/'takeover_world.pkl'),
            'world_sequence':str(a.out/f'{name}_world.json'),'requested_lateral_m':summary['records'][name]['requested_grid_lateral_m'],
            'actual_lateral_m':summary['records'][name]['result']['prefix_perturbation']['actual_lateral_offset_m'],
            'prefix_collision_instances':prefix_checks['ego_collision_instances'],
            'future_collision_instances':future_checks['ego_collision_instances'],'custom_gate':gate,
            'raw_route_progress_m':metrics['raw_route_progress_m'],
            'metric_scope':'raw route projection and custom gate only; not official EPDMS; no normalized progress comparison'}
    (a.out/'summary.json').write_text(json.dumps({'status':'planned_component_diagnostic','test_data_used':False,'accepted_for_training':False,
        'planner':'PDM-Closed native selection, 35 configured proposals, privileged map and tracked actors, then 2Hz resample + LQR 10Hz replay',
        'scope':'NavHard-style lateral endpoints with approximate smooth histories, not official dataset, training labels or generalized planner evaluation',
        'records':records},indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
