"""Search 35 proposals with counterfactual reactive futures; exploratory oracle."""
import argparse
import json
import traceback
from pathlib import Path
import numpy as np
from joint_snapshot_scoring import SAMPLING,build_context,evaluate_candidate,custom_safe_recovery_gate
from pdm_grid_pilot import PDMClosedPlanner,BatchIDMPolicy,SPEED,LATERAL
from qualify_joint_traffic import checks
from worldengine_geometry import relative_poses

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    src=ROOT/'operations/navhard_grid_world_62c1_20261126/results'
    summary=json.loads((src/'summary.json').read_text());assert summary['status']=='component_worlds_only' and not summary['test_data_used']
    a.out.mkdir(parents=True,exist_ok=False);report={'status':'running','test_data_used':False,'accepted_for_training':False,
       'scope':'offline oracle: observes reactive outcomes of all 35 candidates; not an online planner, official EPDMS or train qualification','records':{}}
    try:
        for name in ('zero','minus_0p5'):
            directory=src/name;world,scenario,processor,cache=build_context(directory/'worlds.json',directory/'takeover_world.pkl')
            assert world.step==40
            prefix=json.loads((directory/'worlds.json').read_text())['branches']['route_follow']['world'][:41]
            inputs,init=processor._get_planner_inputs(scenario)
            planner=PDMClosedPlanner(SAMPLING,SAMPLING,BatchIDMPolicy(15.,SPEED,1.,1.5,1.5,3.),LATERAL[1:],100.)
            planner.initialize(init);planner.compute_planner_trajectory(inputs)
            raw=planner._generator._state_array;assert raw.shape==(35,41,11)
            candidates=relative_poses(raw[:,5:41:5,:3],world.ego.rear_axle)
            all_records=[];passed=[]
            for i,poses in enumerate(candidates):
                metrics,physical,frames=evaluate_candidate(world,cache,poses)
                physical_checks=checks(frames,scenario.map_api,world.initial,getattr(world,'traffic_controls',None))
                gate=custom_safe_recovery_gate(metrics,physical_checks)
                item={'index':i,'custom_gate':gate,'raw_route_progress_m':metrics['raw_route_progress_m'],
                      'overlap_instance_count':len(physical_checks['ego_collision_instances']),'metrics':metrics}
                all_records.append(item)
                if gate:passed.append((i,poses,physical,frames,metrics))
                print(json.dumps({'branch':name,**item}),flush=True)
            rec={'requested_lateral_m':summary['records'][name]['requested_grid_lateral_m'],
                 'actual_lateral_m':summary['records'][name]['result']['prefix_perturbation']['actual_lateral_offset_m'],
                 'candidates':all_records,'passing_count':len(passed)}
            if passed:
                i,poses,physical,frames,metrics=min(passed,key=lambda x:(-x[4]['raw_route_progress_m'],x[0]))
                assert frames[0]==prefix[-1]
                seq=prefix[:-1]+frames;assert len(seq)==81
                np.savez_compressed(a.out/f'{name}.npz',target_2hz=poses,executed_10hz=physical)
                (a.out/f'{name}_world.json').write_text(json.dumps(seq,allow_nan=False)+'\n')
                rec.update(selected_index=i,world_sequence=str(a.out/f'{name}_world.json'),selected_raw_progress_m=metrics['raw_route_progress_m'])
            report['records'][name]=rec
        report['status']='finished_diagnostic'
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc())
        raise
    finally:
        (a.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
