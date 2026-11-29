"""BEV-first paired offset recovery with explicit logged traffic replay."""
import argparse,copy,json,traceback
from pathlib import Path
import numpy as np
from qualify_joint_traffic import source,qualify,checks,S4,PDMSimulator
from joint_snapshot_scoring import SAMPLING,build_context,evaluate_candidate,custom_safe_recovery_gate
from navsim.evaluate.pdm_score import get_trajectory_as_array
from pdm_grid_pilot import PDMClosedPlanner,BatchIDMPolicy,SPEED,LATERAL
from worldengine_geometry import relative_poses

ROOT=Path(__file__).resolve().parents[1];TOKEN='be72645dc38f5056'


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    manifest=json.loads((ROOT/'operations/navhard_baseline_selection_20261125/worldengine_front_interaction_probe_20261125/source_manifest.json').read_text())
    assert manifest['test_data_used'] is False
    row=copy.deepcopy(next(x for x in manifest['rows'] if x['source_train_token']==TOKEN))
    assert row['research_split']=='train' and row['official_navtrain_membership']
    row['original_editable_vehicle_asset_ids']=row['editable_vehicle_asset_ids'][:]
    row['editable_vehicle_asset_ids']=[]  # No IDM vehicles: every actor is explicit log replay.
    _,_,initial,_,_,desired=source(row)
    def run(amplitude):
        target=desired[:41].copy();u=np.linspace(0.,1.,41);left=np.stack([-np.sin(target[:,2]),np.cos(target[:,2])],1)
        target[:,:2]+=amplitude*(3*u*u-2*u*u*u)[:,None]*left
        physical=PDMSimulator(S4).simulate_proposals(target[None],initial)[0];yaw=desired[40,2]
        return float((physical[-1,:2]-desired[40,:2])@np.array([-np.sin(yaw),np.cos(yaw)]))
    a.out.mkdir(parents=True,exist_ok=False)
    report={'status':'running','test_data_used':False,'accepted_for_training':False,'records':{},
      'scope':'BEV only; approximate 0 and -0.5m NavHard-grid endpoints; all actors follow logged trajectories, no reactive claim or visual/training qualification'}
    try:
        worlds={}
        for name,desired_lat in [('zero',0.),('minus_0p5',-.5)]:
            lo,hi=-2.,2.;assert run(lo)<=desired_lat<=run(hi)
            for _ in range(13):
                mid=(lo+hi)/2
                if run(mid)<desired_lat:lo=mid
                else:hi=mid
            amplitude=(lo+hi)/2;out=a.out/name;out.mkdir()
            result=qualify(row,out,use_source_traffic_lights=True,prefix_lateral_offset_m=amplitude)
            assert abs(result['prefix_perturbation']['actual_lateral_offset_m']-desired_lat)<=.01
            assert result['initial_IDM_actor_ids']==[]
            world,scenario,processor,cache=build_context(out/'worlds.json',out/'takeover_world.pkl')
            assert not world.manager.agents
            inputs,init=processor._get_planner_inputs(scenario);planner=PDMClosedPlanner(SAMPLING,SAMPLING,BatchIDMPolicy(15.,SPEED,1.,1.5,1.5,3.),LATERAL[1:],100.)
            planner.initialize(init);trajectory=planner.compute_planner_trajectory(inputs)
            assert trajectory.end_time.time_us>=world.ego.time_point.time_us+4_000_000
            absolute=get_trajectory_as_array(trajectory,SAMPLING,world.ego.time_point);assert absolute.shape==(41,11)
            local=relative_poses(absolute[5:41:5,:3],world.ego.rear_axle)
            metrics,physical,frames=evaluate_candidate(world,cache,local)
            future=checks(frames,scenario.map_api,world.initial,getattr(world,'traffic_controls',None))
            prefix=json.loads((out/'worlds.json').read_text())['branches']['route_follow']['world'][:41]
            assert frames[0]==prefix[-1] and len(prefix[:-1]+frames)==81
            seq=prefix[:-1]+frames;assert all(o['source']=='explicit_log_replay' for f in seq for o in f['actors'])
            np.savez_compressed(a.out/f'{name}_pdm.npz',target_2hz=local,executed_10hz=physical)
            (a.out/f'{name}_pdm_world.json').write_text(json.dumps(seq,allow_nan=False)+'\n');worlds[name]=seq
            prefix_collisions=result['takeover_prefix_checks']['ego_collision_instances'];gate=custom_safe_recovery_gate(metrics,future)
            report['records'][name]={'requested_lateral_m':desired_lat,'actual_offset':result['prefix_perturbation'],
              'prefix_collisions':prefix_collisions,'future_collisions':future['ego_collision_instances'],
              'future_custom_gate':gate,'combined_pass':bool(gate and not prefix_collisions),'metrics':metrics,
              'world':str(a.out/f'{name}_pdm_world.json')}
        assert all(x['actors']==y['actors'] for x,y in zip(worlds['zero'],worlds['minus_0p5']))
        report.update(status='finished',paired_actor_records_exactly_equal=True)
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc());raise
    finally:(a.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
