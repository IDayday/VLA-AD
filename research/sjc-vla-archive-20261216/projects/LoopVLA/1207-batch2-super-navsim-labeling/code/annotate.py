"""Generate Alpamayo 2 Super CoC labels from a frozen NAVTRAIN input manifest."""
import argparse
import hashlib
import json
from functools import lru_cache
import os
from pathlib import Path
import pickle
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
from transformers import __version__ as transformers_version

from alpamayo2_super import helper, text_tasks
from alpamayo2_super.config import Alpamayo2SuperConfig
from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
from prepare import CAMERAS, OFFSETS, write_json

MODEL = Path(os.environ.get('SUPER_MODEL', '/mnt/LLM_weight/alpamayo2'))


@lru_cache(maxsize=2)
def read_inputs(path):
    with path.open('rb') as stream:
        return pickle.load(stream)


def load_images(observations, i):
    view_frames = [[] for _ in CAMERAS]
    frame_stamps = []
    source_paths = []
    for k in range(i - 3, i + 1):
        paths, fx, cx, cy, stamp = observations[k]
        frame_stamps.append(stamp)
        source_paths.append(paths)
        decoded = {}
        for j, (camera, path) in enumerate(zip(CAMERAS, paths)):
            if path not in decoded:
                with Image.open(path) as image:
                    decoded[path] = image.convert('RGB')
            image = decoded[path]
            if camera == 6:
                width, height = image.size
                crop_w = round(2 * fx * np.tan(np.deg2rad(15)))
                crop_h = round(crop_w * height / width)
                if not (0 < crop_w <= width and 0 < crop_h <= height):
                    raise ValueError(f'Invalid front tele crop for {path}')
                left = max(0, min(width - crop_w, round(cx - crop_w / 2)))
                top = max(0, min(height - crop_h, round(cy - crop_h / 2)))
                image = image.crop((left, top, left + crop_w, top + crop_h))
            # A common 16:9 canvas at the processor's pixel cap avoids holding 24 full-size JPEGs as floats.
            image = image.resize((588, 336), Image.Resampling.BICUBIC)
            view_frames[j].append(np.asarray(image))
    return torch.from_numpy(np.array(view_frames)).permute(0, 1, 4, 2, 3), frame_stamps, source_paths


def load_sample(row, input_dir):
    observations, trajectories = read_inputs(input_dir / f"{row['log_name']}.pkl")
    i = row['frame_index']
    images, frame_stamps, source_paths = load_images(observations, i)
    tr = trajectories[i]
    xyz = torch.from_numpy(tr[:, :3])[None, None]
    rot = torch.from_numpy(Rotation.from_quat(tr[:, 3:]).as_matrix().astype(np.float32))[None, None]
    t = torch.from_numpy(OFFSETS.astype(np.float32) / 1e6)
    data = {
        'image_frames': images,
        'camera_indices': torch.tensor(list(CAMERAS)),
        'absolute_timestamps': torch.tensor([frame_stamps] * len(CAMERAS), dtype=torch.int64),
        'ego_t0': torch.tensor([frame_stamps[-1]], dtype=torch.int64),
        'ego_t0_frame_idx': torch.tensor([3]),
        'ego_history_xyz': xyz[:, :, :16], 'ego_history_rot': rot[:, :, :16], 'ego_history_tvals': t[:16],
        'ego_future_xyz': xyz[:, :, 16:], 'ego_future_rot': rot[:, :, 16:], 'ego_future_tvals': t[16:],
    }
    return data, source_paths


def load_model():
    cfg = Alpamayo2SuperConfig.from_pretrained(MODEL, vlm_name_or_path=str(MODEL), local_files_only=True)
    model, loading = Alpamayo2Super.from_pretrained(
        MODEL, config=cfg, dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map={'': 'cuda:0'}, local_files_only=True, output_loading_info=True,
    )
    for field in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
        if loading.get(field):
            raise RuntimeError(f'{field} loading Super: {loading[field]}')
    return model.eval()


def label(model, row, input_dir):
    sample, source_paths = load_sample(row, input_dir)
    conditioning = text_tasks.summarize_auto_labeling_conditioning(sample)
    inputs = text_tasks.prepare_text_generation_inputs(sample, model.config, model.tokenizer, task='auto_labeling')
    inputs = helper.to_device(inputs, 'cuda:0')
    seed = int.from_bytes(hashlib.sha256(row['token'].encode()).digest()[:4], 'big')
    errors = []
    for attempt in range(3):
        torch.manual_seed(seed + attempt)
        try:
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                generation = text_tasks.generate_text(model, inputs, top_p=0.98, temperature=0.6, max_new_tokens=1024)
            parsed = generation['cot_auto_labeling_json'][0]
            if not parsed.get('chain_of_causation'):
                raise ValueError('Auto-labeling response has no causal trace')
            return row | {
                'coc': parsed, 'raw_text': generation['cot_auto_labeling'][0], 'seed': seed + attempt,
                'non_null_fields': [key for key, value in parsed.items() if value is not None],
                'generation_attempts': attempt + 1, 'conditioning': conditioning,
                'camera_ids': list(CAMERAS), 'camera_paths_by_frame': source_paths,
            }
        except ValueError as error:
            errors.append(str(error))
    raise ValueError(f"{row['token']}: {errors}")


def read_completed(output, rank):
    tokens = set()
    for path in output.glob(f'rank-{rank:02d}-*.json'):
        if path.stem.endswith(('-receipt', '-errors')):
            continue
        for row in json.loads(path.read_text()):
            if row['token'] in tokens:
                raise ValueError(f"Duplicate prior token: {row['token']}")
            tokens.add(row['token'])
    return tokens


def run(args, model=None):
    torch.set_num_threads(1)
    rows = json.loads(args.manifest.read_bytes())
    rows = [r for r in rows if r['status'] == 'ready'][args.rank::args.ranks]
    if not rows:
        raise ValueError(f'No rows on rank {args.rank}')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    old = read_completed(output, args.rank)
    if not old <= {r['token'] for r in rows}:
        raise ValueError('Existing labels include tokens outside this rank')
    start = time.monotonic()
    todo = [r for r in rows if r['token'] not in old]
    if todo and model is None:
        model = load_model()
        print(f'Rank {args.rank}: loaded Super in {time.monotonic() - start:.2f}s, {transformers_version}', flush=True)
    errors = []
    labeled = 0
    infer_started = time.monotonic()
    for begin in range(0, len(todo), 8):
        records = []
        for row in todo[begin:begin + 8]:
            tick = time.monotonic()
            try:
                record = label(model, row, args.input_dir)
                record['seconds'] = time.monotonic() - tick
                records.append(record)
            except (OSError, ValueError) as error:
                errors.append({'token': row['token'], 'type': type(error).__name__, 'error': str(error)})
        if records:
            append_id = hashlib.sha256(''.join(r['token'] for r in records).encode()).hexdigest()[:16]
            write_json(output / f'rank-{args.rank:02d}-{append_id}.json', records)
        labeled += len(records)
        write_json(output / f'rank-{args.rank:02d}-receipt.json', {
            'status': 'RUNNING', 'completed': len(old) + labeled, 'total': len(rows), 'failed': len(errors),
        })
        print(f'Rank {args.rank}: {len(old) + labeled}/{len(rows)} labeled, {len(errors)} failed', flush=True)
    if errors:
        write_json(output / f'rank-{args.rank:02d}-errors.json', errors)
    status = 'PASS' if len(old) + labeled == len(rows) else 'INCOMPLETE'
    receipt = {'status': status, 'rank': args.rank, 'completed': len(old) + labeled, 'new': labeled,
               'total': len(rows), 'failed': len(errors), 'seconds_since_load': time.monotonic() - infer_started,
               'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
    write_json(output / f'rank-{args.rank:02d}-receipt.json', receipt)
    print(receipt, flush=True)
    return int(status != 'PASS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--ranks', type=int, default=1)
    raise SystemExit(run(parser.parse_args()))
