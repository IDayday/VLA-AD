"""Test simple fixed-deceleration recovery candidates on two TRAIN snapshots."""
import argparse
import json
import traceback
from pathlib import Path
import numpy as np
from joint_snapshot_scoring import build_context,evaluate_candidate,custom_safe_recovery_gate
from qualify_joint_traffic import checks

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    src=ROOT/'operations/navhard_grid_world_62c1_20261126/results'
    summary=json.loads((src/'summary.json').read_text());assert summary['status']=='component_worlds_only' and not summary['test_data_used']
    a.out.mkdir(parents=True,exist_ok=False)
    report={'status':'running','test_data_used':False,'accepted_for_training':False,'records':{},
      'scope':'offline finite fixed-deceleration trajectory sweep on two selected TRAIN snapshots; assumes privileged simulation and replay of each candidate future; no official NavHard or training qualification'}
    try:
        for name in ('zero','minus_0p5'):
            directory=src/name;world,scenario,_,cache=build_context(directory/'worlds.json',directory/'takeover_world.pkl')
            prefix=json.loads((directory/'worlds.json').read_text())['branches']['route_follow']['world'][:41]
            v=float(np.linalg.norm(world.ego.dynamic_car_state.rear_axle_velocity_2d.array));assert v>0
            records=[];passed=[]
            for decel in (3.,4.,5.,6.,7.):
                times=np.arange(1,9,dtype=float)*.5;t=np.minimum(times,v/decel)
                poses=np.stack([v*t-.5*decel*t*t,np.zeros(8),np.zeros(8)],axis=1)
                metrics,physical,frames=evaluate_candidate(world,cache,poses)
                physical_checks=checks(frames,scenario.map_api,world.initial,getattr(world,'traffic_controls',None))
                gate=custom_safe_recovery_gate(metrics,physical_checks)
                rec={'deceleration_reference_mps2':decel,'gate':gate,'metrics':metrics,
                     'overlap_instances':len(physical_checks['ego_collision_instances'])}
                records.append(rec);print(json.dumps({'branch':name,**rec}),flush=True)
                if gate:passed.append((decel,poses,physical,frames,metrics))
            result={'starting_speed_mps':v,'candidates':records,'passing_count':len(passed)}
            if passed:
                decel,poses,physical,frames,metrics=min(passed,key=lambda x:(x[0],-x[4]['raw_route_progress_m']))
                assert frames[0]==prefix[-1] and len(prefix[:-1]+frames)==81
                np.savez_compressed(a.out/f'{name}.npz',target_2hz=poses,executed_10hz=physical)
                (a.out/f'{name}_world.json').write_text(json.dumps(prefix[:-1]+frames,allow_nan=False)+'\n')
                result.update(selected_deceleration_reference_mps2=decel,world_sequence=str(a.out/f'{name}_world.json'))
            report['records'][name]=result
        report['status']='finished_diagnostic'
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc());raise
    finally:
        (a.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
