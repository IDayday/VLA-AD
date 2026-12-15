"""Fixed NAVTEST pairs for a one-card Super planning probe."""
import argparse
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import pickle
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from alpamayo2_super import helper
from alpamayo2_super.chat_template.conversation import build_conversation
from annotate import load_images
from prepare import CAMERAS, DATA, OFFSETS, TASK, local_trajectory, write_json

SEED = 20261121
OUTPUT = TASK / 'work/dsw-plan-score'
COMMANDS = ('Turn left', 'Continue straight', 'Turn right')


@lru_cache(maxsize=1)
def frames_in(path):
    with open(path, 'rb') as stream:
        return pickle.load(stream)


def history_input(case):
    all_frames = frames_in(case['raw_path'])
    i = case['frame_index']
    frames = dict(enumerate(all_frames[i - 3:i + 1], start=i - 3))
    if len(frames) != 4 or frames[i]['token'] != case['token']:
        raise ValueError(f"Unaligned history for {case['token']}")
    times = np.array([f['timestamp'] for f in frames.values()], dtype=np.int64)
    xyz = np.array([f['ego2global_translation'] for f in frames.values()])
    quaternions = np.array([f['ego2global_rotation'] for f in frames.values()])
    history = local_trajectory(times, xyz, quaternions, times[-1], offsets=OFFSETS[:16])
    if history is None:
        raise ValueError(f"Missing pose history for {case['token']}")
    command = int(np.argmax(frames[i]['driving_command']))
    return frames, history, command


def make_cohort():
    corpus = json.loads(DATA.read_bytes())
    by_log = defaultdict(list)
    for i in corpus['indices']['TEST']:
        row = corpus['rows'][i]
        by_log[row['log_name']].append(row)
    cases = []
    sessions = set()
    counts = dict.fromkeys(range(len(COMMANDS)), 0)
    log_order = sorted(by_log, key=lambda log: hashlib.sha256(f'{SEED}:{log}'.encode()).digest())
    for log in log_order:
        rows = sorted(by_log[log], key=lambda row: row['frame_index'])
        if rows[0]['session'] in sessions:
            continue
        pairs = [(a, b) for a, b in zip(rows, rows[1:]) if b['frame_index'] == a['frame_index'] + 1]
        pairs.sort(key=lambda pair: hashlib.sha256(f"{SEED}:{pair[1]['token']}".encode()).digest())
        for first, anchor in pairs:
            try:
                f0, _, a = history_input(first)
                f1, _, b = history_input(anchor)
            except ValueError:
                continue
            t0 = f0[first['frame_index']]['timestamp']
            t1 = f1[anchor['frame_index']]['timestamp']
            if a >= len(COMMANDS) or b not in counts or counts[b] >= 2 or not 450_000 < t1 - t0 < 550_000:
                continue
            if not all((Path(anchor['sensor_root']) / frame['cams'][cam]['data_path']).is_file()
                       for frame in list(f0.values()) + list(f1.values()) for cam in set(CAMERAS.values())):
                continue
            cases.extend((first | {'role': 'previous', 'command': a},
                          anchor | {'role': 'anchor', 'command': b, 'previous_token': first['token']}))
            counts[b] += 1
            sessions.add(anchor['session'])
            break
        if len(sessions) == 6:
            break
    if len(cases) != 12 or len({r['token'] for r in cases}) != 12:
        raise ValueError(f'Incomplete fixed NAVTEST probe: {counts}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / 'cohort.json', cases)
    return cases


def model_inputs(model, processor, case, *, device='cuda:0'):
    frames, history, command = history_input(case)
    if 'command' in case and command != case['command']:
        raise ValueError(f"Unexpected navigation command for {case['token']}")
    if command == 3:
        command = 1  # Follow the existing NAVSIM fallback for an unspecified turn.
    sensors = Path(case['sensor_root'])
    observations = {}
    for k, f in frames.items():
        paths = [str(sensors / f['cams'][cam]['data_path']) for cam in CAMERAS.values()]
        intrinsics = np.asarray(f['cams']['CAM_F0']['cam_intrinsic'])
        observations[k] = (paths, intrinsics[0, 0], intrinsics[0, 2], intrinsics[1, 2], int(f['timestamp']))
    images, _, _ = load_images(observations, case['frame_index'])
    sample = {'image_frames': images, 'camera_indices': torch.tensor(list(CAMERAS)),
              'nav_text': [COMMANDS[command]]}
    messages = build_conversation(
        data=sample, num_tokens_per_history_traj=model.config.tokens_per_history_traj,
        num_tokens_per_future_traj=model.config.tokens_per_future_traj,
        components_order=['image', 'traj_history', 'nav_instruction', 'prompt'],
        components_prompt=['cot', 'traj_future'], generation_mode=True,
        include_camera_ids=model.config.include_camera_ids, camera_ids=sample['camera_indices'],
        include_frame_nums=model.config.frame_label == 'frame_num',
    )
    if messages[-1]['role'] == 'assistant' and not messages[-1]['content']:
        messages.pop()
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, add_vision_id=False)
    tokenized = dict(processor(text=text, images=images.flatten(0, 1).float() / 255., videos=None,
                               padding=False, return_tensors='pt', do_rescale=False))
    orientation = Rotation.from_quat(history[:, 3:]).as_matrix().astype(np.float32)
    return helper.to_device({'tokenized_data': tokenized,
                             'ego_history_xyz': torch.from_numpy(history[:, :3])[None, None],
                             'ego_history_rot': torch.from_numpy(orientation)[None, None]}, device)


def pack_trajectory(case, seed, xyz, rotations, cot, seconds):
    poses = xyz[4:40:5, :2].float().cpu().numpy()
    mat = rotations[4:40:5].float().cpu().numpy()
    plan = np.column_stack((poses, np.arctan2(mat[:, 1, 0], mat[:, 0, 0])))
    if plan.shape != (8, 3) or not np.isfinite(plan).all():
        raise ValueError(f"Invalid prediction for {case['token']}")
    return {'model': 'Alpamayo2-Super', 'token': case['token'], 'candidate_count': 1, 'seeds': [seed],
            'plans': [plan.tolist()], 'seconds': seconds, 'cot': str(cot)}


def predict_case(model, processor, case, seed, prepared=None):
    start = time.monotonic()
    inputs = model_inputs(model, processor, case) if prepared is None else helper.to_device(prepared, 'cuda:0')
    assert set(inputs) == {'tokenized_data', 'ego_history_xyz', 'ego_history_rot'}
    torch.manual_seed(seed)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        xyz, rotations, _, extra = model.sample_trajectories_from_data(
            inputs, num_traj_sets=1, num_traj_samples=1, return_extra=True,
        )
    assert tuple(xyz.shape) == (1, 1, 1, 64, 3)
    return pack_trajectory(case, seed, xyz[0, 0, 0], rotations[0, 0, 0],
                           np.asarray(extra['cot']).reshape(-1)[0], time.monotonic() - start)


def run(model):
    cases = json.loads((OUTPUT / 'cohort.json').read_text())
    processor = helper.get_processor(model.tokenizer, model.config)
    dest = OUTPUT / 'predictions'
    dest.mkdir(exist_ok=True)
    for n, case in enumerate(cases, start=1):
        token = case['token']
        path = dest / f'{token}.json'
        if path.is_file():
            continue
        record = predict_case(model, processor, case, SEED)
        write_json(path, record)
        print(f"Super NAVTEST {n}/{len(cases)} {token} {record['seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', nargs='?', choices=('select', 'predict'), default='select')
    args = parser.parse_args()
    if args.action == 'select':
        make_cohort()
    else:
        from annotate import load_model
        torch.set_num_threads(1)
        run(load_model())
