"""Direct AlpaSim MTGS component on the exact prior WorldEngine snapshot.

Not an AlpaSim runtime, policy, traffic simulation, training sample, or
independent scene reconstruction. A/B toggles one actor at fixed timestamp.
"""
import argparse
import hashlib
import importlib
import json
import pickle
from pathlib import Path
import sys
import time
import types

import cv2
import numpy as np
import torch
from alpasim_mtgs_cache_guard import install as install_pose_cache_guard

ROOT=Path(__file__).resolve().parents[1]


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worlds',type=Path,required=True)
    parser.add_argument('--worldengine-summary',type=Path,required=True)
    parser.add_argument('--pins',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    pins=json.loads(args.pins.read_text())
    for name, expected in pins.items():
        digest=hashlib.sha256()
        with Path(name).open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):digest.update(block)
        assert digest.hexdigest()==expected
    assert str(args.worlds.resolve()) in pins and str(args.worldengine_summary.resolve()) in pins
    world=json.loads(args.worlds.read_text())
    ref=json.loads(args.worldengine_summary.read_text())
    assert not world['test_data_used'] and not world['accepted_for_training']
    assert not ref['test_data_used'] and not ref['accepted_for_training']
    assert Path(ref['world_source']).resolve()==args.worlds.resolve()
    row=world['source_row']; assert row['research_split']=='train' and row['official_navtrain_membership']
    assert str(Path(row['path']).resolve()) in pins
    asset_dir=Path(row['asset_root'])/row['scene_id']
    asset_files={str(p.resolve()) for p in asset_dir.rglob('*') if p.is_file()}
    assert asset_files and asset_files.issubset(pins)
    assert str((asset_dir/'background'/f"{row['scene_id']}.ckpt").resolve()) in pins
    assert str((asset_dir/'video_scene_dict.pkl').resolve()) in pins
    with Path(row['path']).open('rb') as f:scene=pickle.load(f)
    assert scene['id']==row['scene_id']
    assert scene['metadata'].get('digitaltwin_asset_id',scene['id']) == row['scene_id']
    step=world['takeover_step'];frame=world['branches']['route_follow']['world'][step]
    assert frame['step']==step
    matches=[z for z in ref['records'] if z['step']==step]
    assert len(matches)==1
    prior=matches[0];ref_path=Path(prior['image_paths']['CAM_F0'])
    assert str(ref_path.resolve()) in pins and prior['timestamp_us']==frame['timestamp_us']
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    cap=8*1024**3
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    start=time.monotonic()
    package=ROOT/'repos/alpasim-e2e-inspection/plugins/mtgs'
    for name,path in [('alpasim_mtgs',package/'src'),('alpasim_mtgs.server',package/'server')]:
        module=types.ModuleType(name);module.__path__=[str(path)];sys.modules[name]=module
    mtgs=importlib.import_module('alpasim_mtgs.server.engine.mtgs')
    base=importlib.import_module('alpasim_mtgs.server.engine.base_renderer')
    renderer=mtgs.MTGS(device='cuda',asset_folder_path=row['asset_root'],rasterize_mode='antialiased',background_color='black')
    renderer.reset(current_scene_id=row['scene_id'],asset_id=row['scene_id'])
    renderer.mtgs_agent2states=renderer.calibrate_agent_state(np.asarray(scene['metadata']['digitaltwin_ego2globals']))
    for lib in renderer.mtgs_agent2states.values():
        n=torch.linalg.norm(lib['rotation'],dim=-1,keepdim=True)
        assert torch.isfinite(n).all() and (n>1e-8).all()
        lib['rotation']=lib['rotation']/n
    install_pose_cache_guard(renderer)
    actors={item['track_token']:item for item in frame['actors']}
    state={k:np.array([*v['center_xy_heading'][:2],0.,0.,0.,v['center_xy_heading'][2]]) for k,v in actors.items()}
    ego=np.asarray(frame['ego_rear_axle_state']);state['ego']=np.array([ego[0],ego[1],0.,0.,0.,ego[2]])
    target='0ff1b06cf6175b56'
    assert target in state and target in renderer.mtgs_agent2states
    modified={k:v.copy() for k,v in state.items()};modified[target][0]+=2.0
    recon=renderer.recon2global_translation
    recon=np.asarray(recon.detach().cpu() if isinstance(recon,torch.Tensor) else recon,dtype=np.float64)
    expected_supported=(set(renderer.mtgs_agent2states)-{'ego'}) & set(actors)
    expected_supported.add('ego')
    reference_supported=set(prior['actual_poses'])
    pose_errors={}
    for token in sorted(expected_supported & reference_supported):
        local=state[token].copy();local[:2]-=recon[:2]
        pose=renderer.get_agent_pose(token,local,return_matrix=True).detach().cpu().numpy()
        pose[:3,3]+=recon[:3]
        assert token in prior['actual_poses'] and np.isfinite(pose).all()
        reference=np.asarray(prior['actual_poses'][token]['pose'])
        pose_errors[token]=float(np.max(np.abs(pose-reference)))
    def physical_pose(token, input_state):
        local=input_state[token].copy();local[:2]-=recon[:2]
        pose=renderer.get_agent_pose(token,local,return_matrix=True).detach().cpu().numpy()
        pose[:3,3]+=recon[:3]
        return pose
    target_before=physical_pose(target,state);target_after=physical_pose(target,modified)
    cameras={'CAM_F0':scene['cameras']['CAM_F0']}
    images=[];active_sets={}
    for name,agent_states,clear in [('A',state,False),('B_guard',modified,False),
                                    ('B_repeat',modified,False),('A_repeat',state,False)]:
        if clear:renderer._world_cache_key=None
        data=base.RenderState({base.RenderState.TIMESTAMP:frame['timestamp_us'],
            base.RenderState.AGENT_STATE:agent_states,base.RenderState.CAMERAS:cameras,
            base.RenderState.LIDAR:scene['lidar']})
        result=renderer.render(data);torch.cuda.synchronize()
        active_sets[name]=sorted(renderer._active_asset_tokens)
        image=result['cameras']['CAM_F0']['image']
        assert image.dtype==np.uint8 and image.shape==(1080,1920,3) and image.std()>2
        assert cv2.imwrite(str(args.output/f'{name}.png'),image)
        images.append(image)
    previous=cv2.imread(str(ref_path),cv2.IMREAD_COLOR)
    assert previous is not None and previous.shape==images[0].shape
    def diff(a,b):
        x=np.abs(a.astype(np.int16)-b.astype(np.int16))
        return {'changed_pixels':int(np.any(x>0,axis=2).sum()),'max_channel_difference':int(x.max()),'mean_absolute_channel_difference':float(x.mean())}
    forced=ROOT/'operations/alpasim_mtgs_same_world_v2_20261126/results/B_forced_refresh.png'
    assert str(forced.resolve()) in pins
    forced_image=cv2.imread(str(forced),cv2.IMREAD_COLOR)
    assert forced_image is not None and forced_image.shape==images[1].shape
    assert diff(images[0],images[1])['changed_pixels']>0
    assert diff(images[1],images[2])['max_channel_difference']<=1
    assert diff(images[0],images[3])['max_channel_difference']<=1
    assert diff(images[1],forced_image)['max_channel_difference']<=1
    result={'status':'rendered_guard_validation_pending_review','test_data_used':False,'accepted_for_training':False,
        'source_world':str(args.worlds.resolve()),'worldengine_summary':str(args.worldengine_summary.resolve()),
        'asset_files_hashed':len(asset_files),'pinned_inputs_sha256':pins,
        'worldengine_front_image':str(ref_path.resolve()),'scene_id':row['scene_id'],'step':step,
        'timestamp_us':frame['timestamp_us'],'target_actor':target,'actor_world_x_shift_m':2.0,
        'supported_actor_set_matches_reference':expected_supported==reference_supported,
        'reference_only_actor_ids':sorted(reference_supported-expected_supported),
        'alpasim_only_actor_ids':sorted(expected_supported-reference_supported),
        'actual_common_actor_pose_max_abs_errors':pose_errors,
        'actual_supported_poses_match_1e-5':expected_supported==reference_supported and all(v<1e-5 for v in pose_errors.values()),
        'target_actual_translation_delta_xyz_m':(target_after[:3,3]-target_before[:3,3]).tolist(),
        'target_actual_rotation_matrix_max_abs_delta':float(np.max(np.abs(target_after[:3,:3]-target_before[:3,:3]))),
        'active_asset_tokens_by_render':active_sets,
        'worldengine_dynamic_asset_inventory':prior['dynamic_asset_inventory'],
        'camera':'CAM_F0','antialiased':True,'A_vs_B_guard':diff(images[0],images[1]),
        'B_guard_vs_B_repeat':diff(images[1],images[2]),'A_vs_A_repeat':diff(images[0],images[3]),
        'B_guard_vs_prior_forced_refresh':diff(images[1],forced_image),
        'A_vs_previous_worldengine':diff(images[0],previous),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'wall_seconds':time.monotonic()-start,
        'scope':'Direct AlpaSim MTGS component on same source asset/world input/camera as a prior WorldEngine diagnostic; runtime trajectory and active asset handling may differ. Not full AlpaSim runtime, different reconstruction, calibrated equivalence or training qualification. Uses task-local pose-aware cache guard, not an upstream patch.'}
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
