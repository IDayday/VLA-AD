"""Replay an existing TRAIN joint prefix to a 2.5s physics-only checkpoint.

No camera image, learned model or training datum is produced. The metadata
placeholder exists solely to define the local coordinate origin for a later
independent teacher feasibility probe.
"""
import argparse
import copy
import json
import pickle
import time
import traceback
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion
from joint_world import JointWorld,world_frame,ego_state_to_state_array
from qualify_joint_traffic import source
from source_traffic_lights import canonical_source_control_schedule

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_near_lead_signal_probe_20261125'


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();result=dict(status='running',test_data_used=False,optimizer_updates=0,accepted_for_training=False,scope='physics-only same-world t2.5 checkpoint and origin metadata; no sensor images and not policy input')
    try:
        row=json.loads((BASE/'source_manifest.json').read_text())['rows'][0];assert row['source_train_token']=='ad6a857afa8c5f03' and row['research_split']=='train' and row['official_navtrain_membership'];parent=json.loads((BASE/'results'/row['scene_id']/'worlds.json').read_text());assert parent['test_data_used'] is False
        _,scenario,initial,times,logged,_=source(row);controls,control_summary=canonical_source_control_schedule(scenario,80);world=JointWorld(initial,logged,scenario.map_api,times,set(row['editable_vehicle_asset_ids']),traffic_controls=controls)
        expected=parent['branches']['route_follow']['world'];objects,ids=world.snapshot_objects(0);assert world_frame(world.ego,objects,0,ids)==expected[0]
        for k in range(1,26):
            state=np.asarray(expected[k]['ego_rear_axle_state']);actual=world.advance(state);assert actual==expected[k],f'prefix world differs at {k}'
        assert world.step==25 and np.array_equal(ego_state_to_state_array(world.ego),expected[25]['ego_rear_axle_state'])
        ckpt=a.output/'takeover_world.pkl';ckpt.write_bytes(pickle.dumps(world));short={}
        for name,branch in parent['branches'].items():short[name]=dict(world=branch['world'][:66],checks=branch['checks'])
        worlds=dict(parent,takeover_step=25,branches=short,status='component_rollout_completed',accepted_for_training=False,teacher_qualified=False,scope='physics-only t2.5 snapshot from exact saved original prefix; downstream revalidates 4s teacher and controls')
        wp=a.output/'worlds.json';wp.write_text(json.dumps(worlds,allow_nan=False)+'\n')
        with Path(row['source_log_path']).open('rb') as f:raw=pickle.load(f)
        frames=[]
        for h,k in enumerate((10,15,20,25)):
            template=copy.deepcopy(raw[row['source_current_index']+k//5]);frame=expected[k];ego=np.asarray(frame['ego_rear_axle_state']);template['timestamp']=frame['timestamp_us'];template['ego2global_translation']=np.array([ego[0],ego[1],template['ego2global_translation'][2]]);template['ego2global_rotation']=Quaternion(axis=[0,0,1],angle=float(ego[2])).elements
            for camera in template['cams'].values():camera['data_path']='/physics-only-not-a-policy-sensor'
            frames.append(template)
        mp=a.output/'physics_only_origin_frames.pkl';mp.write_bytes(pickle.dumps(frames));obs=a.output/'observation.json';obs.write_text(json.dumps(dict(metadata_path=str(mp),world_source=str(wp),status='physics_only_not_policy_input',test_data_used=False,accepted_for_training=False),indent=2)+'\n')
        result.update(status='passed_physics_only_checkpoint',worlds=str(wp),checkpoint=str(ckpt),observation=str(obs),takeover_step=25,history_steps=[10,15,20,25],lead_token='a247575b71505eaf',branch_support_through_step=65,source_controls=control_summary,initial_IDM_snap=parent['initial_IDM_snap'])
    except Exception:result.update(status='failed',traceback=traceback.format_exc())
    result['wall_seconds']=time.monotonic()-start;(a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:result.get(k) for k in ('status','takeover_step','wall_seconds','traceback')}),flush=True)
    if result['status']!='passed_physics_only_checkpoint':raise SystemExit(1)


if __name__=='__main__':main()
