"""CPU-only native M0 feature contract on previously qualified TRAIN states.

No model weights, optimizer, test observations, or training outputs are used.
This checks feature construction and an input-level future poison, not scene
causality, expert optimality, renderer fidelity or model robustness.
"""
import copy
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'repos/DriveVLA-M0-upstream-7fabe'
sys.path.insert(0,str(REPO));sys.path.insert(1,str(ROOT/'repos/ChainFlow-VLA/nuplan-devkit'));sys.path.insert(2,str(ROOT/'tools'))
from navsim.common.dataclasses import AgentInput,SensorConfig
from navsim.agents.EpisodeDrive.drivevla_features import DriveVLAFeatureBuilder
from joint_vla_training_data import load_plan
import torch


def features(frames,root,builder):
    config=SensorConfig.build_no_sensors();config.cam_f0=[3]
    agent=AgentInput.from_scene_dict_list(frames,Path(root),4,config,load_image_path=True)
    return builder.compute_features(agent)


def main():
    plan_path=ROOT/'operations/g_first_pilot_round1_prepared_20261125/random_synthesis_plan.json'
    plan,rows=load_plan(plan_path); builder=DriveVLAFeatureBuilder(cache_hidden_state=False)
    result=[]
    for entry in plan['records']:
        if entry['kind']!='qualified_joint_recovery': continue
        row=rows[entry['key']]
        with Path(row['metadata_path']).open('rb') as f: frames=pickle.load(f)
        assert len(frames)==4
        actual=features(frames,row['sensor_root'],builder)
        poison=copy.deepcopy(frames[-1]);poison['ego2global_translation']=np.array([999999.,-999999.,987654.]);poison['ego_dynamic_state']=np.array([999.,888.,777.,666.]);poison['driving_command']=np.array([1,0,0,0]);poison['cams']['CAM_F0']['data_path']='/nonexistent/poisoned_future.png'
        poisoned=features(frames+[poison],row['sensor_root'],builder)
        assert set(actual)==set(poisoned) and all(torch.equal(actual[k],poisoned[k]) for k in actual)
        xyz=np.array([np.asarray(f['ego2global_translation'])[:2] for f in frames]);yaw=np.array([Quaternion(*f['ego2global_rotation']).yaw_pitch_roll[0] for f in frames]);dy=xyz-xyz[-1];c,s=np.cos(yaw[-1]),np.sin(yaw[-1]);expected=np.column_stack((c*dy[:,0]+s*dy[:,1],-s*dy[:,0]+c*dy[:,1],np.arctan2(np.sin(yaw-yaw[-1]),np.cos(yaw-yaw[-1])))).astype('float32')
        history=actual['history_trajectory'].numpy(); assert np.allclose(history,expected,atol=1e-5)
        dynamic=np.asarray(frames[-1]['ego_dynamic_state'],dtype='float32');command=np.asarray(frames[-1]['driving_command'],dtype='float32');assert np.array_equal(actual['status_feature'].numpy(),np.concatenate([command,dynamic]));assert np.array_equal(actual['high_command_one_hot'].numpy(),command)
        path=Path(''.join(map(chr,actual['image_path_tensor'].tolist()))).resolve();expected_path=(Path(row['sensor_root'])/frames[-1]['cams']['CAM_F0']['data_path']).resolve();assert path==expected_path and path.is_file()
        visual=json.loads(Path(entry['visual_qualification']).read_text());assert path==Path(visual['image_paths']['CAM_F0']).resolve()
        targets=np.load(row['teacher_path']);teacher=targets['teacher'];physical=targets['teacher_physical_frame'];assert teacher.shape==physical.shape==(8,3) and np.isfinite(teacher).all() and np.isfinite(physical).all()
        world=json.loads(Path(row['world_source']).read_text());state=world['branches']['route_follow']['world'][row['takeover_step']]['ego_rear_axle_state'];p=np.asarray(state[:2]);h=float(state[2]);cp,sp=np.cos(h),np.sin(h);global_target=physical[:,:2]@np.array([[cp,sp],[-sp,cp]])+p;delta=global_target-xyz[-1];native_target=np.column_stack((c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1],np.arctan2(np.sin(physical[:,2]+h-yaw[-1]),np.cos(physical[:,2]+h-yaw[-1]))));target_error=float(np.max(np.abs(teacher-native_target)));assert target_error<1e-6
        result.append(dict(key=row['key'],parent_session=row['parent_session'],source_train_token=row['source_train_token'],current_image=str(path),history_max_error=float(np.max(np.abs(history-expected))),teacher_shape=list(teacher.shape),teacher_frame_rebase_max_error=target_error,input_level_future_poison_equal=True))
    assert len(result)==8
    output=dict(status='passed_CPU_feature_contract',source_plan=str(plan_path),scope='eight existing qualified TRAIN-only diagnostic inputs; no model forward or training; teacher already independently qualified under existing protocol; no new quality or causal-render claim',test_data_used=False,optimizer_updates=0,records=result)
    out=ROOT/'operations/navhard_baseline_selection_20261125/M0_JOINT_INPUT_CONTRACT.json';out.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))


if __name__=='__main__':main()
