"""Offline verification of the planning origin at four development frames in both official protocols."""
import lzma
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

from checkpoint import TASK, checked, digest, now, read, save
from native_cohorts import REC, NAMES


def measure(version):
    sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
    from score import runtime
    from contract import V1_RUN, V2_RUN, V2
    runtime(version)
    from pyquaternion import Quaternion
    data = []
    ref = V1_RUN/'runtime' if version==1 else V2
    operator = ref/'navsim/evaluate/pdm_score.py'
    assert 'relative_to_absolute_poses(initial_ego_state.rear_axle, relative_states)' in operator.read_text()
    for scene in read(checked(NAMES[0])/'manifests/smoke.json'):
        raw = pickle.loads(Path(scene['raw_path']).read_bytes())[scene['frame_index']]
        assert raw['token'] == scene['token']
        path = Path(scene['metric_cache']) if version==1 else V2_RUN/'metric_cache_v2'/scene['log_name']/'unknown'/scene['token']/'metric_cache.pkl'
        ego = pickle.loads(lzma.decompress(path.read_bytes())).ego_state
        anchor = ego.rear_axle
        xy = np.linalg.norm(np.array(raw['ego2global_translation'])[:2] - [anchor.x,anchor.y])
        heading = Quaternion(raw['ego2global_rotation']).yaw_pitch_roll[0]
        angle = abs(np.arctan2(np.sin(heading-anchor.heading),np.cos(heading-anchor.heading)))
        assert int(raw['timestamp'])==ego.time_us and xy < 1e-6 and angle < 1e-6
        data.append(dict(token=scene['token'],position_difference_m=float(xy),heading_difference_rad=float(angle),
                         timestamp_difference_us=int(raw['timestamp'])-ego.time_us))
    save(REC/f'coordinate-v{version}.json', dict(status='verified',protocol=version,frames=data,
         scorer=str(operator),scorer_sha256=digest(operator)))


def main():
    for v in (1,2):
        subprocess.run([sys.executable,'-B',__file__,str(v)],check=True)
    model=TASK.parent/'public/models/Alpamayo2-Edge/config.json'
    action=checked(NAMES[0])/'policy/runtime/alpamayo2_edge/action_space/unicycle_accel_curvature_course.py'
    assert 'UnicycleAccelCurvatureCourseActionSpace' in model.read_text() and 'rig origin (rear-axle centre)' in action.read_text()
    save(REC/'COORDINATES.json',dict(status='verified',utc=now(),model_config_sha256=digest(model),
        action_source_sha256=digest(action),model_origin='rear-axle centre',evaluator_origin='rear axle of initial ego state',
        source_sampling_s=0.1,scoring_waypoints_s=[0.5*i for i in range(1,9)],xy_translation_applied_m=0,
        protocols={str(v):read(REC/f'coordinate-v{v}.json') for v in (1,2)}))


if __name__=='__main__':
    measure(int(sys.argv[1])) if len(sys.argv)>1 else main()
