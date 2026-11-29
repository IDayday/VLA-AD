"""Bounded new-camera rendering qualification at a known TRAIN ego displacement."""
import argparse
import copy
import json
import pickle
import sys
import time
import traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'envs/renderer_packages'))
sys.path.insert(0,str(ROOT/'repos/WorldEngine/projects/SimEngine'))
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from pyquaternion import Quaternion
from worldengine.engine.engine_utils import initialize_engine, initialize_global_config, close_engine
from worldengine.manager.scenario_manager import ScenarioManager
from worldengine.render.base_renderer import RenderState
from worldengine.render.mtgs.mtgs import MTGSRenderEngine

def main():
 p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);p.add_argument('--history',action='store_true');args=p.parse_args()
 args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
 report={'status':'running','scope':'TRAIN renderer qualification only; no recovery training target or closed-loop claim',
         'source':str(args.scene),'new_renders':True,'test_data_used':False,'records':[]}
 try:
  torch.set_num_threads(4)
  scene=pickle.load(args.scene.open('rb'));sid=scene['id']
  inventory=json.loads((ROOT/'operations/WORLDENGINE_ASSET_INTERSECTION_PART127.json').read_text())
  assert inventory['status']=='complete' and sid in inventory['matching_scenario_ids']
  provenance=next(r for r in json.loads((ROOT/'data/worldengine/scenarios/part127_candidates/index.json').read_text()) if r['scene_id']==sid)
  assert provenance['official_navtrain_membership'] and provenance['research_split']=='train'
  tokens=scene['metadata']['nuplan_lidar_pc_tokens'];raw=scene['metadata']['openscene_data_infos_dict']
  frames=[raw[token] for token in tokens]
  assert frames[3]['token']==provenance['source_train_token']
  assert len(frames)>=12 and all(frames[i]['timestamp']<frames[i+1]['timestamp'] for i in range(len(frames)-1))
  cfg=OmegaConf.create({'asset_folder_path':str(ROOT/'data/worldengine/assets_part127')})
  initialize_global_config(cfg);engine=initialize_engine(cfg)
  engine.register_manager('scenario_manager',ScenarioManager({sid:copy.deepcopy(scene)}))
  renderer=MTGSRenderEngine(device='cuda',rasterize_mode='antialiased',background_color='black')
  renderer.reset(sid)
  current_yaw=Quaternion(frames[3]['ego2global_rotation']).yaw_pitch_roll[0]
  world_shift=np.array([-np.sin(current_yaw),np.cos(current_yaw)])  # exactly 1m left at current pose
  indices=list(range(4)) if args.history else [3]
  names=['CAM_F0','CAM_B0','CAM_L0','CAM_R0'] if args.history else ['CAM_F0']
  cameras={n:scene['cameras'][n] for n in names}
  offset=-np.asarray(scene['metadata']['old_origin_in_current_coordinate'])
  images={}
  for condition,shift in [('zero_offset',np.zeros(2)),('lateral_1m',world_shift)]:
   for i in indices:
    frame=frames[i];yaw=Quaternion(frame['ego2global_rotation']).yaw_pitch_roll[0]
    ego_xy=np.array(frame['ego2global_translation'][:2])+shift
    agents={}
    for token,track in scene['object_track'].items():
     if token=='ego':continue
     state=track['state']
     if not bool(np.asarray(state['valid'][i]).item()):continue
     pos=np.asarray(state['position'][i],dtype=float).copy();pos[:2]+=offset
     agents[token]=np.array([pos[0],pos[1],0.,0.,0.,float(np.asarray(state['heading'][i]).item())])
    agents['ego']=np.array([ego_xy[0],ego_xy[1],0.,0.,0.,yaw])
    requested_agents={k:v.copy() for k,v in agents.items()}
    state=RenderState({RenderState.TIMESTAMP:int(frame['timestamp']),RenderState.AGENT_STATE:agents,
                       RenderState.CAMERAS:cameras,RenderState.LIDAR:scene['lidar']})
    # Native renderer keys dynamic-world cache only by timestamp; explicitly
    # invalidate between alternative states at the same timestamp.
    renderer.timestamp=None
    rendered=renderer.render(state)
    pose=np.asarray(rendered['ego2global'])
    # MTGS get_agent_pose uses the matrix-column planar heading convention;
    # calibrated pitch/roll make it differ slightly from quaternion Euler yaw.
    rendered_yaw=float(np.arctan2(pose[1,0],pose[0,0]))
    rendered_quaternion_yaw=float(Quaternion(matrix=pose[:3,:3]).yaw_pitch_roll[0])
    yaw_error=abs((rendered_yaw-yaw+np.pi)%(2*np.pi)-np.pi)
    assert np.isfinite(pose).all() and np.max(np.abs(pose[:2,3]-ego_xy))<1e-6 and yaw_error<1e-6
    paths={}
    for name in names:
     bgr=rendered['cameras'][name]['image'];assert bgr.shape==(1080,1920,3) and bgr.dtype==np.uint8
     assert float(bgr.std())>2., 'Empty/constant rendering'
     path=args.output/f'{condition}_history{i}_{name}.png';assert cv2.imwrite(str(path),bgr)
     paths[name]=str(path);images[(condition,i,name)]=bgr
    report['records'].append({'condition':condition,'history_index':i,'source_token':frame['token'],
                             'timestamp':int(frame['timestamp']),'requested_ego_xy_heading':[float(ego_xy[0]),float(ego_xy[1]),float(yaw)],
                             'rendered_ego2global':pose.tolist(),'yaw_error':yaw_error,'image_paths':paths,
                             'requested_heading_convention':'source pyquaternion.yaw_pitch_roll[0]',
                             'rendered_planar_heading_convention':'native MTGS atan2(R[1,0],R[0,0])',
                             'rendered_quaternion_yaw':rendered_quaternion_yaw,
                             'actor_state_global':{k:v.tolist() for k,v in requested_agents.items()},
                             'sensor_calibration':{k:{key:np.asarray(val).tolist() for key,val in info.items()} for k,info in cameras.items()},
                             'history_motion':'Constant global translation preserves source velocities/accelerations; no reactive traffic in this probe'})
    print(json.dumps({'condition':condition,'history_index':i,'cameras':len(names)}),flush=True)
  differences=[]
  for i in indices:
   for name in names:
    a=images[('zero_offset',i,name)].astype(float);b=images[('lateral_1m',i,name)].astype(float)
    difference=float(np.abs(a-b).mean());assert difference>0
    differences.append({'history_index':i,'camera':name,'mean_absolute_pixel_change':difference})
  torch.cuda.synchronize()
  report.update(status='passed_numeric_qualification_visual_review_pending',scene_id=sid,parent_session=provenance['parent_session'],
                research_split='train',camera_change=differences,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                image_count=len(indices)*len(names)*2)
 except Exception:
  report.update(status='failed',traceback=traceback.format_exc());raise
 finally:
  report['wall_seconds']=time.monotonic()-start
  (args.output/'summary.json').write_text(json.dumps(report,indent=2))
  print(json.dumps({k:v for k,v in report.items() if k not in ['records']}),flush=True)

if __name__=='__main__':main()
