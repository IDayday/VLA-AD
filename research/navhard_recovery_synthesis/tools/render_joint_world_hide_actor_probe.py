"""Render saved ego and supported actor states of a CPU joint-world probe.

This creates a diagnostic artifact only. Visual quality, teacher and learner
qualification are separate; no sample here is accepted for model training.
"""
import argparse
import copy
import json
import pickle
import time
import traceback
from pathlib import Path

from render_recovery_histories import (np, torch, cv2, OmegaConf, initialize_global_config,
    initialize_engine, close_engine, RecordedRenderSceneManager, MTGSRenderEngine, RenderState, NAMES)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worlds', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allocator-cap-gib', type=int, choices=[8])
    p.add_argument('--history-only', action='store_true', help='Render only the saved takeover history; future branches need not qualify.')
    p.add_argument('--hide-actor', required=True, choices=['0ff1b06cf6175b56'], help='Diagnostic transparency ablation; never use as model input.')
    p.add_argument('--render-depth', action='store_true', help='Save native expected-depth maps for conservative visibility review.')
    args = p.parse_args()
    world = json.loads(args.worlds.read_text())
    assert world['test_data_used'] is False and world['status'] == 'component_rollout_completed'
    assert world['accepted_for_training'] is False
    row = world['source_row']
    assert row['research_split'] == 'train' and row['official_navtrain_membership']
    takeover = world.get('takeover_step', 40)
    assert takeover >= 15 and takeover % 5 == 0
    if args.history_only:
        prefix_check = world['takeover_prefix_checks']
        assert prefix_check.get('metric_protocol_valid',prefix_check['signal_assumption_passed'])
        assert not world['takeover_prefix_checks']['ego_collision_instances']
    else:
        assert all(b['checks'].get('metric_protocol_valid',b['checks']['signal_assumption_passed']) for b in world['branches'].values())
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = {'status':'running', 'world_source':str(args.worlds), 'test_data_used':False,
              'takeover_step':takeover, 'history_only':args.history_only,
              'metric_protocol':world.get('traffic_control_protocol','empty_controls_signal_free_only'),
              'accepted_for_training':False, 'records':[],
              'complete_actor_visual_consistency_qualified':False,
              'scope':'Actor hidden in renderer only for ghost diagnostic; no policy, label, sample or training use. All physical states remain unchanged. Other unsupported actors may be absent or baked into background.'}
    torch.set_num_threads(4)
    try:
        if args.allocator_cap_gib is not None:
            cap = args.allocator_cap_gib * 1024**3
            torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
            report['torch_allocator_cap_bytes'] = cap
        scene = pickle.load(open(row['path'],'rb'))
        assert scene['id'] == row['scene_id']
        cfg = OmegaConf.create({'asset_folder_path':row['asset_root']})
        initialize_global_config(cfg)
        engine = initialize_engine(cfg)
        engine.register_manager('scenario_manager', RecordedRenderSceneManager(copy.deepcopy(scene)))
        renderer = MTGSRenderEngine(device='cuda', rasterize_mode='antialiased', background_color='black',render_depth=args.render_depth)
        renderer.reset(row['scene_id'])
        assert row['source_train_token']=='62c1b2b3e013541a' and args.hide_actor in renderer.node_types
        hidden=renderer.gaussian_models[renderer.submodel_names[args.hide_actor]]
        raw_opacity=hidden.gauss_params['opacities'];assert torch.isfinite(raw_opacity).all()
        report['hidden_actor_diagnostic']={'token':args.hide_actor,'original_opacity_logits_min':float(raw_opacity.min()),'original_opacity_logits_max':float(raw_opacity.max()),'intervention':'set this asset opacity logits to -100 in memory only; no physical actor removed'}
        raw_opacity.fill_(-100.);assert float(torch.sigmoid(raw_opacity).max())<1e-35
        # Acquired object quaternion parameters can be non-unit. The native
        # matrix conversion assumes unit quaternions. Normalize only this
        # task-local pose library so every edited rigid actor uses an SE(3) pose.
        norms = {}
        for token, library in renderer.digitaltwin_agent2states.items():
            length = torch.linalg.norm(library['rotation'],dim=-1,keepdim=True)
            assert torch.isfinite(length).all() and (length > 1e-8).all()
            norms[token] = [float(length.min()),float(length.max())]
            library['rotation'] = library['rotation'] / length
        report['original_pose_library_quaternion_norm_ranges'] = norms
        report['pose_library_quaternions_normalized_in_memory'] = True
        cameras = {name:scene['cameras'][name] for name in NAMES}
        condition = f'takeover_t{takeover / 10:g}'
        report['takeover_condition'] = condition
        conditions = [(condition,world['branches']['route_follow']['world'],
                       list(range(takeover - 15, takeover + 1, 5)))]
        if not args.history_only:
            end = takeover + 40
            conditions += [(name+f'_t{end / 10:g}',branch['world'],list(range(end - 15,end + 1,5)))
                           for name,branch in world['branches'].items()]
        for condition, sequence, steps in conditions:
            output = args.output/condition;output.mkdir()
            for history, step in enumerate(steps):
                frame = sequence[step]
                assert frame['step'] == step
                timestamp = frame['timestamp_us']
                actors = {a['track_token']:a for a in frame['actors']}
                editable = set(renderer.digitaltwin_agent2states)-{'ego'}
                changed = {t for t,a in actors.items() if a['source']=='reactive_IDM'}
                assert changed.issubset(editable), f'Reactive actors without editable assets: {changed-editable}'
                unsupported = []
                for token in sorted(actors.keys()-renderer.node_types.keys()):
                    actor = actors[token]
                    unsupported.append({'track_token':token,'kind':actor['kind'],
                        'source':actor['source'],'speed_mps':float(np.linalg.norm(actor['velocity_xy'])),
                        'ego_distance_m':float(np.linalg.norm(np.array(actor['center_xy_heading'][:2])-
                                             np.array(frame['ego_rear_axle_state'][:2]))),
                        'render_behavior':'No separate asset; state ignored, may be baked into background'})
                # Inventory every dynamic reconstruction asset at this timestamp;
                # assets not edited must agree with explicit logged membership.
                inventory = {}
                for token in editable:
                    model = renderer.gaussian_models[renderer.submodel_names[token]]
                    absolute_times = model.log_timestamps+model.log_start_time
                    assert float(absolute_times.min()) <= timestamp <= float(absolute_times.max())
                    _, trans, _ = model._get_log_pose_from_timestamp(timestamp)
                    logged_present = bool(torch.isfinite(trans).all() and trans[2] < 1000)
                    if token not in actors:
                        assert not logged_present, f'Unlabelled visible dynamic asset: {token}'
                    inventory[token] = {'explicit_world_present':token in actors,
                                        'asset_log_present':logged_present,
                                        'reactive_edit':token in changed}
                state = {t:np.array([*a['center_xy_heading'][:2],0.,0.,0.,a['center_xy_heading'][2]])
                         for t,a in actors.items()}
                ego = np.asarray(frame['ego_rear_axle_state'])
                state['ego'] = np.array([ego[0],ego[1],0.,0.,0.,ego[2]])
                requested = {k:v.copy() for k,v in state.items()}
                renderer.timestamp = None  # Different branches can reuse a time.
                render_start = time.monotonic()
                result = renderer.render(RenderState({RenderState.TIMESTAMP:timestamp,
                    RenderState.AGENT_STATE:state, RenderState.CAMERAS:cameras, RenderState.LIDAR:scene['lidar']}))
                torch.cuda.synchronize()
                render_seconds = time.monotonic()-render_start
                actual = {}
                for token in sorted((editable & actors.keys()) | {'ego'}):
                    matrix = renderer.get_agent_pose(token,state[token],return_matrix=True).cpu().numpy()
                    matrix[:3,3] += renderer.recon2global_translation[:3]
                    assert np.isfinite(matrix).all()
                    orthogonality = float(np.max(np.abs(matrix[:3,:3].T@matrix[:3,:3]-np.eye(3))))
                    assert orthogonality < 1e-8 and abs(np.linalg.det(matrix[:3,:3])-1)<1e-8
                    assert np.max(np.abs(matrix[:2,3]-requested[token][:2]))<1e-6
                    yaw = np.arctan2(matrix[1,0],matrix[0,0])
                    assert abs((yaw-requested[token][-1]+np.pi)%(2*np.pi)-np.pi)<1e-6
                    actual[token] = {'pose':matrix.tolist(),'rotation_orthogonality_error':orthogonality}
                assert np.max(np.abs(result['ego2global']-np.array(actual['ego']['pose'])))<1e-8
                paths, depth_paths = {}, {}
                for name in NAMES:
                    im = result['cameras'][name]['image']
                    assert im.shape == (1080,1920,3) and im.dtype == np.uint8 and im.std()>2
                    path = output/f'history{history}_{name}.png'
                    assert cv2.imwrite(str(path),im)
                    paths[name] = str(path)
                    if args.render_depth:
                        depth = result['cameras'][name]['depth']
                        assert depth.shape in [(1080,1920),(1080,1920,1)]
                        assert np.isfinite(depth).all() and (depth >= 0).all()
                        depth_path = output/f'history{history}_{name}_expected_depth.npz'
                        np.savez_compressed(depth_path,depth=depth.squeeze())
                        depth_paths[name] = str(depth_path)
                local_ego = requested['ego'][:2]-renderer.recon2global_translation[:2]
                lib = np.asarray(scene['metadata']['digitaltwin_ego2globals'])
                index = int(np.argmin(np.linalg.norm(lib[:,:2,3]-local_ego,axis=1)))
                report['records'].append({'condition':condition,'history_index':history,'step':step,
                    'timestamp_us':timestamp,'world_actors':frame['actors'],'actual_poses':actual,
                    'world_actors_without_separate_asset':unsupported,
                    'dynamic_asset_inventory':inventory,'image_paths':paths,'depth_paths':depth_paths,'render_seconds':render_seconds,
                    'ego_calibration_library_index':index,
                    'ego_calibration_library_skipped':bool(scene['metadata']['digitaltwin_library_skipped'][index]),
                    'ego_calibration_xy_distance_m':float(np.linalg.norm(lib[index,:2,3]-local_ego))})
                print(json.dumps({'condition':condition,'step':step,'render_seconds':render_seconds}),flush=True)
        report.update(status='rendered_actor_ablation_diagnostic_not_for_model_input',
                      image_count=4*len(report['records']),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc())
        raise
    finally:
        report['wall_seconds'] = time.monotonic()-start
        (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        close_engine()


if __name__=='__main__':
    main()
