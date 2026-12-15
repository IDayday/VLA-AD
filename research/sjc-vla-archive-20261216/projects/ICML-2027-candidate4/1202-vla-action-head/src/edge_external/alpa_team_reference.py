"""Bind the accepted team G2 expert run and match its first real camera input."""
import asyncio
from contextlib import aclosing
import hashlib
from io import BytesIO
import json
from pathlib import Path
import statistics
import sys

from alpasim_utils.logs import async_read_pb_log
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
sys.path.append(str(HERE.parent))
from alpasim_contract import ALPA, SEED, digest, population, read, write


TEAM = ALPA / '1127-batch4-edge-navsim-posttraining/selection/alpasim/dlc/edge1127-b4-alpasim-g2-e004-full-s20261122-a1'
LOCAL = TASK / 'runtime/edge-external/alpasim/dsw-v2'
SLOTS = {0: 'camera_cross_left_120fov', 1: 'camera_front_wide_120fov', 2: 'camera_cross_right_120fov',
         3: 'camera_rear_left_70fov', 5: 'camera_rear_right_70fov', 6: 'camera_front_tele_30fov'}


def frame_sha(payload):
    rgb = np.asarray(Image.open(BytesIO(payload)))
    if rgb.shape != (1080, 1920, 3) or rgb.dtype != np.uint8:
        raise ValueError(f'Unexpected six-camera frame resolution or dtype: {rgb.shape}/{rgb.dtype}')
    plane = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    h = hashlib.sha256(f'{tuple(plane.shape)}:torch.uint8'.encode())
    h.update(plane)
    return h.hexdigest()


async def images_at_first_request(asl, want_times):
    actual, state, observed, kinematics, seed = {}, [], [], [], None
    async with aclosing(async_read_pb_log(str(asl), raise_on_malformed=True)) as records:
        async for record in records:
            kind = record.WhichOneof('log_entry')
            if kind == 'driver_session_request':
                seed = record.driver_session_request.random_seed
            elif kind == 'driver_camera_image':
                image = record.driver_camera_image.camera_image
                key = (image.logical_id, image.frame_end_us)
                if key in want_times:
                    actual[key] = frame_sha(image.image_bytes)
            elif kind in ('driver_ego_trajectory', 'navigation_instruction'):
                message = getattr(record, kind)
                message.ClearField('session_uuid')
                if kind == 'navigation_instruction':
                    message.ClearField('debug_info')
                    available = message
                else:
                    available = message.trajectory
                    for item in message.dynamic_states:
                        kinematics.append([getattr(getattr(item, category), axis)
                            for category in ('linear_velocity', 'linear_acceleration', 'angular_velocity', 'angular_acceleration')
                            for axis in ('x', 'y', 'z')])
                state.append((kind, hashlib.sha256(message.SerializeToString(deterministic=True)).hexdigest()))
                observed.append((kind, hashlib.sha256(available.SerializeToString(deterministic=True)).hexdigest()))
            elif kind == 'driver_request':
                return seed, record.driver_request.time_now_us, actual, state, observed, kinematics
    raise ValueError(f'No driver request in {asl}')


def main():
    plan = read(TEAM / 'run/batch.json')
    accepted = read(TEAM / 'accepted.json')
    proof = read(TEAM / 'acceptance/acceptance.json')
    checkpoint = Path(accepted['checkpoint']) / 'model.safetensors'
    model_sha = read(TASK / 'delivery/edge-g2-actual-action/manifest.json')['frozen_g2_checkpoint_sha256']
    if not checkpoint.is_file() or checkpoint.parent.name != 'checkpoint-5268' or plan['checkpoint'] != str(checkpoint.parent):
        raise ValueError('The accepted team reference does not use the designated G2 checkpoint')
    if (accepted['seed'], accepted['coverage'], accepted['plan_sha256'], len(accepted['devices'])) != (SEED, 875, digest(TEAM / 'run/batch.json'), 16):
        raise ValueError('Unexpected native team benchmark receipt')
    cohort = population()
    if {r['clip_id'] for r in proof['rollouts']} != set(cohort) or len(proof['rollouts']) != 875:
        raise ValueError('The accepted team native rollout population differs')
    local_case = read(LOCAL / 'plan.json')['cases'][0]['clip_id']
    baseline, = [r for r in proof['rollouts'] if r['clip_id'] == local_case]
    subject, = (LOCAL / 'rank-00/native-soft-mix/input_trace').glob('*.jsonl')
    with subject.open() as source:
        first = json.loads(next(source))
    pixels = first['observation']
    t0 = first['t0_us']
    keys = [(SLOTS[slot], t0+dt) for slot, dt in zip(pixels['camera_slots'], pixels['capture_offsets_us'], strict=True)]
    asl = Path(baseline['rollout_directory']) / 'rollout.asl'
    seed, anchor, archive, expert_state, expert_observed, expert_kinematics = asyncio.run(images_at_first_request(asl, set(keys)))
    current, = (LOCAL / 'rank-00/native-soft-mix/receipts').glob('*.json')
    current_asl = Path(read(current)['rollout_directory']) / 'rollout.asl'
    _, _, _, current_state, current_observed, current_kinematics = asyncio.run(images_at_first_request(current_asl, set()))
    max_difference = np.max(np.abs(np.asarray(expert_kinematics)-np.asarray(current_kinematics)), axis=0)
    matches = [archive.get(key) == value for key, value in zip(keys, pixels['capture_sha256'], strict=True)]
    seconds = sorted(row['seconds'] for row in proof['rollouts'])
    max_rank = max(sum(read(z)['seconds'] for z in folder.glob('receipts/*.json')) for folder in (TEAM / 'run').glob('rank-*'))
    write(LOCAL.parent / 'accepted-team-g2-reference.json', {'scope': 'native G2 reference with 64 native 10 Hz waypoints',
         'scenes': len(cohort), 'seed': SEED, 'checkpoint_path': str(checkpoint), 'checkpoint_registered_sha256': model_sha,
         'accepted_reference': str(TEAM / 'accepted.json'), 'accepted_reference_sha256': digest(TEAM / 'accepted.json'),
         'raw_rollout_receipts': str(TEAM / 'acceptance/acceptance.json'), 'evaluation': accepted['evaluation'],
         'seconds': {'mean': statistics.mean(seconds), 'median': statistics.median(seconds),
                     'p90': seconds[int(.9*len(seconds))], 'maximum': seconds[-1], 'max_rank_total': max_rank},
         'first_native_input_sample': {'clip': local_case, 'seed_matches': seed == SEED, 'planning_time_matches': anchor == t0,
                'expected_captured_images': len(keys), 'available_archive_images': len(archive), 'matched_image_hashes': sum(matches),
                'all_pixels_equal': all(matches), 'ego_history_and_navigation_rpc_equal': expert_state == current_state,
                'model_visible_ego_pose_and_navigation_equal': expert_observed == current_observed,
                'auxiliary_kinematics_max_abs_by_field': dict(zip(('vx','vy','vz','ax','ay','az','wx','wy','wz','alphax','alphay','alphaz'),
                                                                    max_difference.tolist(), strict=True)),
                'ego_history_and_navigation_rpc_records': len(expert_state),
                'team_asl': str(asl), 'current_trace_sha256': digest(subject)}})


if __name__ == '__main__':
    main()
