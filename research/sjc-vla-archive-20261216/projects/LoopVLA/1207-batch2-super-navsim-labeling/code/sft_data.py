"""Frozen NAVSIM inputs for the official Super trajectory loss."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from annotate import load_sample
from full_navtest import MANIFEST, RUN, SEED, read
from plan_probe import CAMERAS, COMMANDS, frames_in
from prepare import DATA, TASK, write_json

SFT = TASK / 'work/sft'
INPUT = TASK / 'work/input'
RELEASE = '/mnt/LLM_weight/alpamayo2'
KEYS = ('token', 'raw_path', 'frame_index', 'sensor_root', 'log_name', 'session', 'metric_cache')
GOALS = (21425, 42850, 64275, 85699)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    SFT.mkdir(parents=True, exist_ok=True)
    receipt = read(INPUT / 'summary.json')
    if receipt['manifest_sha256'] != digest(INPUT / 'manifest.json') or receipt['source_sha256'] != digest(DATA):
        raise ValueError('Phase 1 data identities changed')
    corpus = read(DATA)
    split = {name: {corpus['rows'][i]['token']: corpus['rows'][i] for i in corpus['indices'][name]}
             for name in ('TRAIN', 'TUNE', 'TEST')}
    prepared = read(INPUT / 'manifest.json')
    train_set = [r for r in prepared if r['split'] == 'TRAIN']
    assert len(train_set) == 85813 and {r['token'] for r in train_set} == set(split['TRAIN'])
    train = [row | {key: split['TRAIN'][row['token']][key] for key in ('raw_path', 'sensor_root')} for row in train_set
             if row['status'] == 'ready']
    assert len(train) == GOALS[-1] and sum(r['trajectory_source'] == 'nuplan_pose' for r in train) == 37602
    tune = [{key: row[key] for key in KEYS} for row in split['TUNE'].values()]
    tune.sort(key=lambda row: (row['log_name'], row['frame_index']))
    index = TASK.parents[1] / 'Alpamayo/1127-batch4-edge-navsim-posttraining/selection/index/TUNE.json'
    assert len(tune) == 17475 and {(r['token'], r['log_name'], r['frame_index']) for r in tune} == {tuple(r) for r in read(index)}
    test = read(MANIFEST)
    baseline = read(RUN / 'ACCEPTED.json')
    assert len(test) == 12146 and {r['token'] for r in test} == set(split['TEST'])
    assert baseline['manifest_sha256'] == digest(MANIFEST) and baseline['seed'] == SEED
    datasets = {'train': train, 'tune': tune, 'test': test}
    for first, second in (('train', 'tune'), ('train', 'test'), ('tune', 'test')):
        for key in ('token', 'session'):
            assert {r[key] for r in datasets[first]}.isdisjoint(r[key] for r in datasets[second])
    for name, rows in datasets.items():
        write_json(SFT / f'{name}.json', rows)
    write_json(SFT / 'input-accepted.json', {'status': 'PASS', 'seed': SEED,
               'scenes': {name: len(rows) for name, rows in datasets.items()},
               'hashes': {name: digest(SFT / f'{name}.json') for name in datasets},
               'source': str(INPUT / 'manifest.json'), 'baseline': baseline})


def make_processor(config):
    from alpamayo2_sft.processor import Alpamayo2SuperProcessor

    return Alpamayo2SuperProcessor(config)


def tokenize_training_example(data, config, processor):
    from alpamayo2_super.chat_template.conversation import build_conversation, construct_traj_future

    # Keep the exact evaluated user/assistant prefix while supervising only the future answer.
    ids = data['camera_indices']
    images = data['image_frames']
    messages = build_conversation(
        data=data, num_tokens_per_history_traj=config.tokens_per_history_traj,
        num_tokens_per_future_traj=config.tokens_per_future_traj,
        components_order=['image', 'traj_history', 'nav_instruction', 'prompt'],
        components_prompt=['cot', 'traj_future'], generation_mode=True,
        include_camera_ids=config.include_camera_ids, camera_ids=ids,
        include_frame_nums=config.frame_label == 'frame_num',
    )
    if messages[-1] != {'role': 'assistant', 'content': []}:
        raise ValueError('Expected an open assistant response in the baseline prompt')
    messages[-1]['content'] = construct_traj_future(config.tokens_per_future_traj)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, add_vision_id=False)
    result = dict(processor(text=text, images=images.flatten(0, 1).float() / 255.,
                            videos=None, padding=False, return_tensors='pt', do_rescale=False))
    return result | {'_label_components': ['traj_future'], '_generation_mode': False}


class TrainDataset(Dataset):
    """Use only frozen TRAIN rows and the already-audited real future poses."""

    def __init__(self, rows, config, navigation=None):
        self.rows = rows
        self.config = config
        self.navigation = navigation
        self.processor = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.processor is None:
            self.processor = make_processor(self.config)
        row = self.rows[index]
        if row['split'] != 'TRAIN' or row['status'] != 'ready':
            raise ValueError(f"Ineligible optimization sample {row['token']}")
        data, _ = load_sample(row, INPUT)
        if self.navigation is None:
            frame = frames_in(row['raw_path'])[row['frame_index']]
            if frame['token'] != row['token'] or int(data['ego_t0'][0]) != frame['timestamp']:
                raise ValueError(f"Mismatched time or token {row['token']}")
            command = int(np.argmax(frame['driving_command']))
        else:
            command = self.navigation[row['token']]
        data['nav_text'] = [COMMANDS[1 if command == 3 else command]]
        for name in ('ego_history_xyz', 'ego_history_rot', 'ego_future_xyz', 'ego_future_rot'):
            data[name] = data[name].squeeze(0)
        if data['image_frames'].shape != (len(CAMERAS), 4, 3, 336, 588) or data['ego_future_xyz'].shape != (1, 64, 3):
            raise ValueError(f"Unexpected SFT sample shape {row['token']}")
        data['tokenized_data'] = tokenize_training_example(data, self.config, self.processor.processor)
        data['token'] = row['token']
        return data


def collator(config):
    from alpamayo2_sft.processor import Alpamayo2SuperCollator

    official = Alpamayo2SuperCollator(config, max_length=6144, pad_to_fixed_length=False)

    def collate(samples):
        result = official(samples)
        ids = result['tokenized_data']['input_ids']
        start, placeholder, end = (config.traj_ids[key] for key in ('future_start', 'future_pad', 'future_end'))
        traj_mask = (ids == start) | (ids == placeholder) | (ids == end)
        expected = config.tokens_per_future_traj + 2
        if not torch.all(traj_mask.sum(dim=1) == expected) or torch.any(traj_mask & ~result['labels_mask']):
            raise ValueError('Future supervision must cover exactly the trajectory span in the assistant reply')
        result['labels_mask'] = traj_mask
        result['case_tokens'] = [sample['token'] for sample in samples]
        return result

    return collate


if __name__ == '__main__':
    freeze()
