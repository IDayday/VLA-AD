"""Launch the team NavSafe PPU simulator with scene-native multicamera observations."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DATA = Path('/mnt/data_and_weight/Public_Space/NavSafe/full_test')
CAMERAS = ('CAM_F0', 'CAM_L0', 'CAM_R0', 'CAM_L2', 'CAM_R2')


def inventory(token):
    archive = DATA / token / f'{token}.usdz'
    with zipfile.ZipFile(archive) as stream:
        rig = json.loads(stream.read('rig_trajectories.json'))
        import yaml
        metadata = yaml.safe_load(stream.read('metadata.yaml'))
    known = sorted(metadata['sensors']['camera_ids'])
    if len(rig['rig_trajectories']) != 1:
        raise ValueError('This NavSafe renderer requires a single rig trajectory')
    trajectory = rig['rig_trajectories'][0]
    output = {}
    for name in CAMERAS:
        camera = 'camera_pcam_' + name.removeprefix('CAM_').lower()
        key = f'{camera}@{token}'
        calibration = rig['camera_calibrations'][key]
        model = calibration['camera_model']
        if model['type'] != 'opencv-pinhole':
            raise ValueError(f'Camera model outside the calibrated renderer contract: {key}')
        times = np.asarray(trajectory['cameras_frame_timestamps_us'][key], dtype=np.int64)[:, 0]
        if not len(times) or np.any(np.diff(times) <= 0) or len(times) != len(trajectory['cameras_frame_T_rig_worlds'][key]):
            raise ValueError(f'Missing or nonmonotonic capture trajectory: {key}')
        output[name] = (known.index(camera), key, calibration, times)
    return output


def install_adapter(arm):
    from navsafe.policy.registry import register_policy
    from navsafe.policy.sensor.recogdrive import ReCogDriveAdapter
    from navsafe.policy.sensor.utils.frames import renderer_bgr_to_rgb
    from navsafe.policy.sensor.vla_client import VLASubprocessClient, local_velocity_acceleration, navsim_command_one_hot
    from navsafe.render import ppu_experimental as renderer
    from navsafe.utils.camera_utils import NAVSIM_CAM_CONFIGS

    base = renderer.PPUExperimentalRenderer

    class SceneRenderer(base):
        def setup(self, scenario_data, env=None):
            super().setup(scenario_data, env)
            self.cameras = inventory(renderer.SCENE)
            self.last_step = None
            self.last_capture = None

        def get_camera_images(self, ego_state, cam_configs, agent_states=None):
            if set(cam_configs) != set(CAMERAS):
                raise ValueError(f'Expected the matched real G2 camera rig, received {set(cam_configs)}')
            if self.last_step == self.step:
                return self.last_capture
            captured = {}
            for name in CAMERAS:
                self.camera_idx, self.cam_key, self.cal, self.camera_ts = self.cameras[name]
                if name == 'CAM_F0':
                    captured[name] = super().get_camera_images(ego_state, {'CAM_F0': cam_configs[name]}, agent_states)['CAM_F0']
                    continue
                # Preserve the original front-only actor diagnostic denominator.
                folder = os.environ.pop('NAVSAFE_PPU_DIAGNOSTIC_DIR')
                try:
                    captured[name] = super().get_camera_images(ego_state, {'CAM_F0': cam_configs[name]}, agent_states)['CAM_F0']
                finally:
                    os.environ['NAVSAFE_PPU_DIAGNOSTIC_DIR'] = folder
            self.last_step = self.step
            self.last_capture = self.last_images = captured
            return captured

    renderer.PPUExperimentalRenderer = SceneRenderer

    @register_policy('candidate4_edge_external')
    class Adapter(ReCogDriveAdapter):
        def load_model(self):
            self.client = VLASubprocessClient(str(HERE / 'navsafe_policy_python.sh'), str(HERE / 'navsafe_policy_server.py'), ['--arm', arm])
            self.model = self.client
            self.last_frame = None
            self.camera_calibration = inventory(os.environ['NAVSAFE_PPU_SCENE'])['CAM_F0'][2]['camera_model']['parameters']
            self.frame_dir = Path(self._tmpdir.name)
            self.trace = Path(os.environ['EDGE_NAVSAFE_TRACE'])

        def get_camera_configs(self):
            return {name: {**NAVSIM_CAM_CONFIGS[name], 'width': 1920, 'height': 1080} for name in CAMERAS}

        def prepare_input(self, images, ego_state, scenario_data, frame_id):
            if set(images) != set(CAMERAS) or any(image.shape != (1080, 1920, 3) or image.dtype != np.uint8 for image in images.values()):
                raise ValueError('Missing a scene-native camera image')
            if self.last_frame is not None and frame_id < self.last_frame:
                raise ValueError('NavSafe camera frames moved backward')
            names = {}
            params = self.camera_calibration
            focal, centre, size = params['focal_length'], params['principal_point'], params['resolution']
            for name, bgr in images.items():
                path = self.frame_dir / f'{name}.npy'
                np.save(path, renderer_bgr_to_rgb(bgr))
                names[name] = str(path)
            position = list(map(float, ego_state['position'][:2]))
            heading = float(ego_state['heading'])
            v, a = local_velocity_acceleration(ego_state)
            self.last_frame = int(frame_id)
            return {'images': names, 'front_calibration': [focal[0]*1920/size[0], centre[0]*1920/size[0], centre[1]*1080/size[1]],
                    'position': position, 'heading': heading, 'motion': [*map(float, v), *map(float, a)],
                    'command': int(np.argmax(navsim_command_one_hot(ego_state))), 'frame': int(frame_id), 'seed': 0}

        def run_inference(self, model_input):
            result = super().run_inference(model_input)
            with self.trace.open('a') as sink:
                sink.write(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('token')
    parser.add_argument('out', type=Path)
    parser.add_argument('arm')
    parser.add_argument('--frames', type=int, default=1200)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(TASK / 'runtime/edge-external/navsafe'):
        raise ValueError('Expected a task-local NavSafe attempt output')
    if os.environ['NAVSAFE_PPU_SCENE'] != args.token:
        raise ValueError('Scene and renderer environment do not match')
    engine = Path(os.environ['NAVSAFE_TEAM_ENGINE'])
    source = DATA / args.token / 'arrow'
    recipes = engine / 'NavSafe-infty/navsafe/benchmark/recipes/benchmark'
    from navsafe.benchmark.editing.autoselect import resolve_recipe
    recipe = resolve_recipe(source, recipe_dir=recipes)
    if recipe.edited:
        os.environ['NAVSAFE_PPU_EDITED_SCENE'] = '1'
    else:
        os.environ.pop('NAVSAFE_PPU_EDITED_SCENE', None)
    os.environ.update(NAVSAFE_EVAL_SEED='0', PY123D_RECENTER='1', NAVSAFE_PPU_DISABLE_RECIPE_SHA='1',
                      NAVSAFE_PPU_DIAGNOSTIC_DIR=str(out), NAVSAFE_PPU_FULL_SWEEP='1',
                      EDGE_NAVSAFE_TRACE=str(out / 'policy.jsonl'))
    install_adapter(args.arm)
    sys.argv = [str(engine / 'NavSafe-infty/navsafe/cli/eval_entry.py'), '--py123d-data-root', str(source),
                '--render-backend', 'ppu_experimental', '--model-type', 'candidate4_edge_external',
                '--checkpoint', args.arm, '--traffic-mode', 'semi_reactive', '--controller', 'lqr', '--execution-mode', 'controller',
                '--ego-replay-frames', '8', '--replan-rate', '5', '--sim-dt', '0.1', '--eval-seed', '0',
                '--eval-frames', str(args.frames), '--route-time-limit-s', '120', '--terminate-on-collision',
                '--camera-resolution-scale', '1.0', '--recipe-dir', str(recipes), '--output-dir', str(out), '--log-level', 'INFO']
    runpy.run_module('navsafe.cli.eval_entry', run_name='__main__')


if __name__ == '__main__':
    main()
