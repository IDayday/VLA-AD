"""New TRAIN histories from a frozen source manifest and explicit offsets."""
import argparse
import copy
import json
import pickle
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'envs/renderer_packages'))
sys.path.insert(0, str(ROOT / 'repos/WorldEngine/projects/SimEngine'))
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from pyquaternion import Quaternion
from worldengine.engine.engine_utils import initialize_engine, initialize_global_config, close_engine
from worldengine.manager.scenario_manager import ScenarioManager
from worldengine.manager.base_manager import BaseManager
from worldengine.render.base_renderer import RenderState
from worldengine.render.mtgs.mtgs import MTGSRenderEngine
from worldengine_geometry import world_annotations

NAMES = ['CAM_F0', 'CAM_B0', 'CAM_L0', 'CAM_R0']


class RecordedRenderSceneManager(BaseManager):
    """Expose recorded geometry to MTGS; no traffic/map simulation is claimed."""
    def __init__(self, scene):
        super().__init__()
        self.recorded_scene = scene

    @property
    def current_scene(self):
        return self.recorded_scene


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    spec = json.loads(args.manifest.read_text())
    assert spec['test_data_used'] is False and spec['stage'] == 'new_TRAIN_renderer_qualification'
    assert 0 < len(spec['scenes']) <= 10 and len(spec['offsets_m']) <= 7 and spec['offsets_m'][0] == 0
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    start = time.monotonic()
    report = {'status': 'running', 'manifest': str(args.manifest), 'records': [],
              'test_data_used': False, 'scope': 'New rendered TRAIN histories; CPU teacher and fidelity gate separate'}
    try:
        for row in spec['scenes']:
            assert row['research_split'] == 'train' and row['official_navtrain_membership']
            coverage = json.loads(Path(row['coverage_report']).read_text())
            assert row['scene_id'] in coverage['qualified_scene_ids']
            scene = pickle.load(open(row['path'], 'rb'))
            assert scene['id'] == row['scene_id']
            sid = scene['id']
            frames = [scene['metadata']['openscene_data_infos_dict'][token]
                      for token in scene['metadata']['nuplan_lidar_pc_tokens']]
            assert len(frames) >= 12 and frames[3]['token'] == row['source_train_token']
            cfg = OmegaConf.create({'asset_folder_path': row['asset_root']})
            initialize_global_config(cfg)
            engine = initialize_engine(cfg)
            manager = (RecordedRenderSceneManager(copy.deepcopy(scene))
                       if scene['dataset'] == 'asset_local_render_only' else ScenarioManager({sid: copy.deepcopy(scene)}))
            engine.register_manager('scenario_manager', manager)
            renderer = MTGSRenderEngine(device='cuda', rasterize_mode='antialiased', background_color='black')
            renderer.reset(sid)
            if 'digitaltwin_recon2world_translation' in scene['metadata']:
                assert np.max(np.abs(np.asarray(renderer.recon2global_translation) -
                                     np.asarray(scene['metadata']['digitaltwin_recon2world_translation']))) < 1e-8
            current_yaw = Quaternion(frames[3]['ego2global_rotation']).yaw_pitch_roll[0]
            left = np.array([-np.sin(current_yaw), np.cos(current_yaw)])
            cameras = {name: scene['cameras'][name] for name in NAMES}
            for lateral in spec['offsets_m']:
                condition = 'zero_offset' if lateral == 0 else ('lateral_' + str(lateral).replace('-', 'neg').replace('.', 'p'))
                directory = args.output / sid / condition
                directory.mkdir(parents=True)
                for i in range(4):
                    frame = frames[i]
                    yaw = Quaternion(frame['ego2global_rotation']).yaw_pitch_roll[0]
                    ego_xy = np.asarray(frame['ego2global_translation'][:2]) + lateral * left
                    world = world_annotations(frame)
                    agents = {token: np.array([box[0], box[1], 0., 0., 0., box[6]])
                              for token, box in zip(world['track_tokens'], world['gt_boxes'])}
                    agents['ego'] = np.array([ego_xy[0], ego_xy[1], 0., 0., 0., yaw])
                    requested = {key: value.copy() for key, value in agents.items()}
                    state = RenderState({RenderState.TIMESTAMP: int(frame['timestamp']),
                                         RenderState.AGENT_STATE: agents, RenderState.CAMERAS: cameras,
                                         RenderState.LIDAR: scene['lidar']})
                    renderer.timestamp = None
                    rendered = renderer.render(state)
                    pose = np.asarray(rendered['ego2global'])
                    assert np.isfinite(pose).all() and np.max(np.abs(pose[:2, 3] - ego_xy)) < 1e-6
                    planar = float(np.arctan2(pose[1, 0], pose[0, 0]))
                    assert abs((planar - yaw + np.pi) % (2 * np.pi) - np.pi) < 1e-6
                    library_index = None
                    library_skipped = None
                    if 'digitaltwin_library_skipped' in scene['metadata']:
                        library = np.asarray(scene['metadata']['digitaltwin_ego2globals'])
                        local_xy = ego_xy - np.asarray(renderer.recon2global_translation[:2])
                        library_index = int(np.argmin(np.linalg.norm(library[:, :2, 3] - local_xy, axis=1)))
                        library_skipped = bool(scene['metadata']['digitaltwin_library_skipped'][library_index])
                    paths = {}
                    for name in NAMES:
                        image = rendered['cameras'][name]['image']
                        assert image.shape == (1080, 1920, 3) and image.dtype == np.uint8 and image.std() > 2
                        path = directory / f'history{i}_{name}.png'
                        assert cv2.imwrite(str(path), image)
                        paths[name] = str(path)
                    # Capture actual per-asset planar placement, including
                    # calibrated z/tilt, instead of equating requests with output.
                    actual_actors = {}
                    for token in renderer.digitaltwin_agent2states:
                        if token == 'ego' or token not in agents:
                            continue
                        matrix = renderer.get_agent_pose(token, agents[token], return_matrix=True).detach().cpu().numpy()
                        matrix[:3, 3] += renderer.recon2global_translation[:3]
                        actual_actors[token] = matrix.tolist()
                    report['records'].append({
                        'scene_id': sid, 'source_path': row['path'], 'parent_session': row['parent_session'],
                        'research_split': 'train', 'source_token': frame['token'], 'source_train_token': frames[3]['token'],
                        'condition': condition, 'lateral_offset_m': lateral, 'history_index': i,
                        'timestamp': int(frame['timestamp']), 'rendered_ego2global': pose.tolist(),
                        'requested_ego_xy_heading': [float(ego_xy[0]), float(ego_xy[1]), float(yaw)],
                        'rendered_planar_heading': planar,
                        'rendered_quaternion_heading': float(Quaternion(matrix=pose[:3, :3]).yaw_pitch_roll[0]),
                        'calibration_library_index': library_index,
                        'calibration_library_frame_skipped': library_skipped,
                        'actor_state_global': {key: value.tolist() for key, value in requested.items()},
                        'actual_dynamic_actor_poses': actual_actors,
                        'image_paths': paths,
                        'sensor_calibration': {name: {key: np.asarray(value).tolist() for key, value in calibration.items()}
                                               for name, calibration in cameras.items()},
                        'coverage_report': row['coverage_report'],
                        'actor_coordinate_source': 'original NAVSIM annotations projected with official planar convention',
                        'planning_heading_rule': 'Downstream uses actual returned full pose and native NAVSIM Quaternion yaw; effective heading difference is retained'})
                print(json.dumps({'scene_id': sid, 'condition': condition, 'images': 16}), flush=True)
            del renderer
            close_engine()
            torch.cuda.empty_cache()
        torch.cuda.synchronize()
        report.update(status='rendered_pending_metadata_teacher_visual_qualification',
                      image_count=len(report['records']) * 4, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except Exception:
        report.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        report['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2))
        print(json.dumps({k: v for k, v in report.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
