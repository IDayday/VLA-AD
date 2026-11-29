"""Exploratory front-camera 5 Hz replay of two pinned 10 Hz simulated worlds.

The output is a qualitative diagnostic, not qualified training data. The world
includes actors that MTGS cannot independently render; see per-frame inventory.
"""
import argparse
import copy
import hashlib
import json
import pickle
import time
import traceback
from pathlib import Path

from render_recovery_histories import (np, torch, cv2, OmegaConf, initialize_global_config,
    initialize_engine, close_engine, RecordedRenderSceneManager, MTGSRenderEngine, RenderState)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'operations/be726_zero_pdm_20261126/results'
OFFSET = ROOT/'operations/train_navhard_recovery_bev_20261126/results'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    src = BASE/'zero/worlds.json'
    zero_gate=json.loads((BASE/'summary.json').read_text())
    offset_gate=json.loads((OFFSET/'summary.json').read_text())
    assert zero_gate['combined_prefix_future_pass'] and not zero_gate['test_data_used']
    selected=[x for x in offset_gate['records'] if x['token']=='be72645dc38f5056']
    assert len(selected)==1 and selected[0]['status']=='pdm_component_pass' and not offset_gate['test_data_used']
    worlds = {'zero':BASE/'zero_pdm_world.json','minus_0p5':Path(selected[0]['pdm_world'])}
    parent = json.loads(src.read_text())
    assert parent['status']=='component_rollout_completed' and not parent['test_data_used'] and not parent['accepted_for_training']
    row = parent['source_row']
    assert row['research_split']=='train' and row['official_navtrain_membership']
    trajectories = {k:json.loads(v.read_text()) for k,v in worlds.items()}
    assert all(len(seq)==81 and [f['step'] for f in seq]==list(range(81)) for seq in trajectories.values())
    assert trajectories['zero'][0] == trajectories['minus_0p5'][0]
    assert trajectories['zero'][:41]==parent['branches']['route_follow']['world'][:41]
    other=json.loads((OFFSET/'be72645dc38f5056/worlds.json').read_text())
    assert trajectories['minus_0p5'][:41]==other['branches']['route_follow']['world'][:41]
    for seq in trajectories.values():
        assert all(seq[i+1]['timestamp_us']-seq[i]['timestamp_us']==100000 for i in range(len(seq)-1))
    args.output.mkdir(parents=True,exist_ok=False)
    report={'status':'running','source_world':str(src),'sha256':{str(x):sha(x) for x in [src,*worlds.values()]},
            'source_scene_id':row['scene_id'],'takeover_step':40,'replay_hz':10,'render_hz':5,
            'video_start_s':-2.0,'video_end_s':4.0,'camera':'CAM_F0','accepted_for_training':False,'test_data_used':False,
            'scope':'exploratory NavHard-grid lateral endpoint comparison with approximate smooth histories, PDM recovery and IDM-supported actors; unsupported actors may be missing or baked in background; not official NavHard or training qualified',
            'records':[]}
    start=time.monotonic(); torch.set_num_threads(4)
    try:
        torch.cuda.set_per_process_memory_fraction(8*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
        scene=pickle.load(open(row['path'],'rb')); assert scene['id']==row['scene_id']
        cfg=OmegaConf.create({'asset_folder_path':row['asset_root']}); initialize_global_config(cfg)
        engine=initialize_engine(cfg); engine.register_manager('scenario_manager',RecordedRenderSceneManager(copy.deepcopy(scene)))
        renderer=MTGSRenderEngine(device='cuda',rasterize_mode='antialiased',background_color='black',render_depth=False)
        renderer.reset(row['scene_id'])
        for library in renderer.digitaltwin_agent2states.values():
            norm=torch.linalg.norm(library['rotation'],dim=-1,keepdim=True)
            assert torch.isfinite(norm).all() and (norm>1e-8).all()
            library['rotation']=library['rotation']/norm
        editable=set(renderer.digitaltwin_agent2states)-{'ego'}
        cameras_all={name:scene['cameras'][name] for name in ('CAM_F0','CAM_B0','CAM_L0','CAM_R0')}
        prior_cameras=None
        for branch,seq in trajectories.items():
            out=args.output/branch;out.mkdir()
            # 5 Hz display plus the otherwise missing 2 Hz historical times.
            for idx in sorted(set(range(20,81,2)) | {25,35}):
                frame=seq[idx]; timestamp=frame['timestamp_us']; actors={a['track_token']:a for a in frame['actors']}
                changed={t for t,a in actors.items() if a['source']=='reactive_IDM'}
                assert changed.issubset(editable),f'reactive actors without asset: {changed-editable}'
                missing=[{'track_token':t,'kind':actors[t]['kind'],
                          'distance_m':float(np.linalg.norm(np.array(actors[t]['center_xy_heading'][:2])-np.array(frame['ego_rear_axle_state'][:2])))}
                         for t in sorted(actors.keys()-renderer.node_types.keys())]
                state={t:np.array([*a['center_xy_heading'][:2],0.,0.,0.,a['center_xy_heading'][2]]) for t,a in actors.items()}
                ego=frame['ego_rear_axle_state']; state['ego']=np.array([ego[0],ego[1],0.,0.,0.,ego[2]])
                renderer.timestamp=None
                cameras=cameras_all if idx in (25,30,35,40) else {'CAM_F0':cameras_all['CAM_F0']}
                if tuple(cameras)!=prior_cameras:
                    renderer.sensor_caches=None
                    prior_cameras=tuple(cameras)
                rendered=renderer.render(RenderState({RenderState.TIMESTAMP:timestamp,RenderState.AGENT_STATE:state,
                    RenderState.CAMERAS:cameras,RenderState.LIDAR:scene['lidar']}))
                pose=np.asarray(rendered['ego2global']); assert np.max(np.abs(pose[:2,3]-np.asarray(ego[:2])))<1e-6
                for token in changed:
                    mat=renderer.get_agent_pose(token,state[token],return_matrix=True).cpu().numpy()
                    mat[:3,3]+=renderer.recon2global_translation[:3]
                    assert np.max(np.abs(mat[:2,3]-np.asarray(actors[token]['center_xy_heading'][:2])))<1e-6
                paths={}
                for camera in cameras:
                    im=rendered['cameras'][camera]['image']; assert im.shape==(1080,1920,3) and im.dtype==np.uint8 and im.std()>2
                    path=out/(f'frame_{frame["step"]:03d}.png' if camera=='CAM_F0' else f'frame_{frame["step"]:03d}_{camera}.png')
                    assert cv2.imwrite(str(path),im);paths[camera]=str(path)
                path=Path(paths['CAM_F0'])
                report['records'].append({'branch':branch,'step':frame['step'],'time_s':(frame['step']-40)/10,'timestamp_us':timestamp,
                    'path':str(path),'image_paths':paths,'rendered_ego2global':pose.tolist(),'image_sha256':sha(path),'ego_xy_heading':ego[:3],
                    'reactive_actor_ids':sorted(changed),'unsupported_actor_count':len(missing),'unsupported_actors':missing})
                print(json.dumps({'branch':branch,'step':frame['step']}),flush=True)
        torch.cuda.synchronize()
        report.update(status='rendered_diagnostic_not_training_qualified',peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc());raise
    finally:
        report['wall_seconds']=time.monotonic()-start
        (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        close_engine()


if __name__=='__main__':
    main()
