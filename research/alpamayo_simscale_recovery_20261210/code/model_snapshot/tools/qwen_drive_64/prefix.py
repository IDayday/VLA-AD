"""The same frozen driving-pretrained prefix/pooling path for cache and deployment."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path('/mnt/project/DriveVLA-M0')
QWEN_SOURCE = ROOT/'artifacts/navsafe_runtime/qwen_drive_1_official/src'
sys.path.insert(0,str(QWEN_SOURCE))
from qwen_drive import CameraFrame, DrivingScene, QwenDriveForPlanning

DEFAULT_CHECKPOINT = ROOT/'artifacts/navsafe_runtime/runs/qwen_drive_1_20261128/model'
FEATURE_SPEC = 'qwendrive35_native2560_prefix_direct_3cam4time_current8x8_history4x4_text16_actualtime_v2'


def scene_from_record(row):
    statuses=row['ego_statuses'];assert len(statuses)==4 and len(row['images'])==4
    poses=np.asarray([s['ego_pose'] for s in statuses],dtype=np.float64);poses[:,2]=np.unwrap(poses[:,2])
    source_times=np.asarray(row.get('source_history_timestamps',[-1500000,-1000000,-500000,0]),dtype=np.float64)
    source_times=(source_times-source_times[-1])/1e6
    target=np.linspace(-1.5,0,16)
    history=np.stack([np.interp(target,source_times,poses[:,j]) for j in range(3)],-1)
    def vectors(key):
        v=np.asarray([s[key] for s in statuses],dtype=np.float64);c=np.cos(poses[:,2]);s=np.sin(poses[:,2])
        rotated=np.stack([c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1]],-1)
        return np.stack([np.interp(target,source_times,rotated[:,j]) for j in range(2)],-1)
    command=np.asarray(statuses[-1]['driving_command'],dtype=np.float32)
    if command.shape!=(4,):raise ValueError('NAVSIM command must be [left,straight,right,unknown]')
    nav={0:1,1:0,2:2,3:0}[int(command.argmax())]
    views={view:[CameraFrame(image=frame[cam]) for frame in row['images']] for view,cam in zip(('<FRONT VIEW>','<FRONT LEFT VIEW>','<FRONT RIGHT VIEW>'),('CAM_F0','CAM_L0','CAM_R0'))}
    instruction=None
    # Preserve the released prompt for normal 2 Hz inputs. Dropped observations
    # must not be mislabeled as evenly spaced camera frames.
    nominal=np.array([-1.5,-1.,-.5,0.])
    if np.max(np.abs(source_times-nominal))>.06:
        lines=''.join(f' t{t:+.3f}s: ({pose[0]:.4f}, {pose[1]:.4f}, {pose[2]:.4f});\n' for t,pose in zip(source_times,poses))
        command_text=('GO STRAIGHT','TURN LEFT','TURN RIGHT')[nav]
        instruction='The input images are organized by camera view. Each view contains 4 observed temporal frames at times '+str([round(float(t),3) for t in source_times])+' seconds relative to the current frame.\n1. Historical trajectories (x, y, heading) in the current ego rear-axle coordinate system, x forward and y left:\n'+lines+'2. Active navigation command: ['+command_text+']'
    return DrivingScene(views=views,history=history,history_velocity=vectors('ego_velocity'),history_acceleration=vectors('ego_acceleration'),ego_velocity=statuses[-1]['ego_velocity'],ego_acceleration=statuses[-1]['ego_acceleration'],driving_command=command,nav_command=nav,instruction_text=instruction,token=row['token'])


def pool_prefix(hidden, input_ids, grids, image_token_id, merge_size):
    """Retain camera/time/spatial identities and pool actual, unpadded grids."""
    ids=input_ids[0];locations=torch.where(ids==image_token_id)[0]
    if len(grids)!=12:raise ValueError('expected three cameras with four observed times')
    prefix=[];camera=[];time=[];positions=[];offset=0
    for i,(temporal,height,width) in enumerate(grids.tolist()):
        if temporal!=1 or height%merge_size or width%merge_size:raise ValueError('unsupported image grid')
        h,w=height//merge_size,width//merge_size;count=h*w
        segment=locations[offset:offset+count]
        if len(segment)!=count or (count>1 and not (segment[1:]-segment[:-1]==1).all()):raise ValueError('image token spans do not agree with grid')
        image=hidden[0,segment].transpose(0,1).reshape(1,hidden.shape[-1],h,w).float()
        side=8 if i%4==3 else 4
        pooled=F.adaptive_avg_pool2d(image,(side,side))[0].permute(1,2,0).reshape(-1,hidden.shape[-1])
        prefix.append(pooled.to(hidden.dtype));camera.extend([i//4]*len(pooled));time.extend([i%4]*len(pooled))
        yy,xx=torch.meshgrid(torch.linspace(-1,1,side),torch.linspace(-1,1,side),indexing='ij');positions.append(torch.stack([xx,yy],-1).reshape(-1,2))
        offset+=count
    if offset!=len(locations):raise ValueError('extra or missing image tokens')
    text=torch.where(ids!=image_token_id)[0][-16:]
    if len(text)!=16:raise ValueError('prompt has insufficient text tokens')
    prefix.append(hidden[0,text]);camera.extend([3]*16);time.extend([4]*16)
    positions.append(torch.stack([torch.linspace(-1,1,16),torch.zeros(16)],-1))
    result={'prefix':torch.cat(prefix).cpu(),'camera_id':torch.tensor(camera),'time_id':torch.tensor(time),'spatial_xy':torch.cat(positions),'prefix_mask':torch.ones(352,dtype=torch.bool)}
    if result['prefix'].shape[0]!=352 or not torch.isfinite(result['prefix']).all():raise ValueError('invalid native prefix')
    return result


class FrozenDrivingPrefix:
    def __init__(self,checkpoint=DEFAULT_CHECKPOINT,device='cuda'):
        self.device=torch.device(device)
        import json
        runtime_checkpoint=checkpoint
        ready=Path('/tmp/drivevla_qwendrive35_runtime_20261202/READY.json')
        if ready.is_file():
            mirror=json.loads(ready.read_text())
            if mirror.get('state')=='complete' and mirror.get('source_checkpoint')==str(checkpoint):
                runtime_checkpoint=mirror['model_directory']
        wrapper,info=QwenDriveForPlanning.from_pretrained(str(runtime_checkpoint),dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
        missing=[key for key in info.get('missing_keys',[]) if not key.startswith('planning_expert.')]
        if missing or info.get('unexpected_keys') or info.get('mismatched_keys'):raise RuntimeError(f'backbone weights mismatch: {info}')
        self.config=wrapper.config;self.processor=wrapper.processor
        self.model=wrapper.vlm.model.to(self.device).eval().requires_grad_(False)
        self.dimension=self.config.vlm_config.text_config.hidden_size
        del wrapper
        self.checkpoint=str(checkpoint)

    @torch.inference_mode()
    def __call__(self,row):
        scene=scene_from_record(row)
        data=self.processor(scene,with_reasoning=False,device=self.device)
        outputs=self.model(input_ids=data['input_ids'],pixel_values=data['pixel_values'],image_grid_thw=data['image_grid_thw'],mm_token_type_ids=(data['input_ids']==self.config.vlm_config.image_token_id).long(),use_cache=False)
        result=pool_prefix(outputs.last_hidden_state,data['input_ids'],data['image_grid_thw'],self.config.vlm_config.image_token_id,self.config.image_spatial_merge_size)
        result.update(ego=torch.from_numpy(scene.ego_status),feature_spec=FEATURE_SPEC,backbone_checkpoint=self.checkpoint,token=row['token'],log_name=row.get('log_name',''))
        # Closed-loop observations have no future labels. Dataset cache files
        # may keep labels as separate metadata, never as a prefix input.
        if 'gt_trajectory' in row:result['gt_trajectory']=torch.tensor(row['gt_trajectory'],dtype=torch.float32)
        return result
