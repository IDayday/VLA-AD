"""Node-local tensor storage for immutable native-generator scorer examples.

This is an I/O transformation, with no resampling or numerical conversion of
the observed BF16 prefix. Cache construction does not run checksums, numerical
comparisons, or a second evaluation of existing labels.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import socket
import time

import numpy as np
import torch

from tools.qwen_drive_64.bank_records import LABEL_KEYS
from tools.qwen_drive_64.complete_navtrain_scorer_data import CompleteNavtrainScorerScenes
from tools.qwen_drive_64.recovery import write_json
from tools.qwen_drive_64.training_data import INPUT_KEYS


def source_row(token, origin, features, banks):
    feature = torch.load(Path(features) / (token + '.pt'), map_location='cpu', weights_only=False)
    row = {key: feature[key] for key in INPUT_KEYS}
    row.update(label_row(token, origin, banks))
    return row


def label_row(token, origin, banks):
    with np.load(Path(banks[origin]['scored']) / (token + '.npz'), allow_pickle=False) as labels:
        return {key: torch.from_numpy(labels[key].copy())
                for key in ('candidate_trajectories',) + LABEL_KEYS}


def storage_array(value):
    value = value.detach().cpu().contiguous()
    return value.view(torch.uint16).numpy() if value.dtype == torch.bfloat16 else value.numpy()


def maps_for(root, metadata, mode):
    return {key: np.memmap(root / item['file'], dtype=np.dtype(item['storage_dtype']),
                           mode=mode, shape=(len(metadata['tokens']), *item['shape']))
            for key, item in metadata['fields'].items()}


def build_rows(cache, report, worker, start, end):
    torch.set_num_threads(1)
    root = Path(cache); metadata = json.loads((root / 'metadata.json').read_text())
    writable = dict(metadata)
    if metadata.get('reused_observed_keys'):
        writable['fields'] = {key: value for key, value in metadata['fields'].items()
                              if key not in metadata['reused_observed_keys']}
    maps = maps_for(root, writable, 'r+')
    started = time.monotonic()
    for index in range(start, end):
        token = metadata['tokens'][index]
        row = (label_row(token, metadata['origins'][index], metadata['banks'])
               if metadata.get('reused_observed_keys') else
               source_row(token, metadata['origins'][index], metadata['features'], metadata['banks']))
        for key, value in row.items():
            maps[key][index] = storage_array(value)
        completed = index - start + 1
        if completed % 512 == 0:
            write_json(Path(report) / 'workers' / f'{worker:02d}.json',
                       dict(state='running', completed=completed, expected=end-start,
                            seconds=time.monotonic()-started))
    for array in maps.values():
        array.flush()
    value = dict(state='complete', completed=end-start, expected=end-start,
                 seconds=time.monotonic()-started)
    write_json(Path(report) / 'workers' / f'{worker:02d}.json', value)
    return value


class MMapScorerScenes:
    def __init__(self, root):
        self.root = Path(root)
        metadata = json.loads((self.root / 'metadata.json').read_text())
        if metadata['state'] != 'complete':
            raise RuntimeError('tensor cache construction is still in progress')
        self.tokens = metadata['tokens']; self.fields = metadata['fields']
        self.maps = maps_for(self.root, metadata, 'r')

    def __len__(self):
        return len(self.tokens)

    def batch(self, indices, device, keys=None):
        indices = np.asarray(indices, dtype=np.int64)
        result = {}
        for key, array in self.maps.items():
            if keys is not None and key not in keys:
                continue
            # Advanced indexing allocates an owned batch; no full-cache copy.
            value = torch.from_numpy(array[indices])
            if self.fields[key]['torch_dtype'] == 'torch.bfloat16':
                value = value.view(torch.bfloat16)
            if key == 'prefix' and device.type == 'cpu':
                value = value.float()
            if device.type == 'cuda':
                value = value.pin_memory()
            result[key] = value.to(device, non_blocking=True)
        return result

    def close(self):
        self.maps.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--reuse-observed-cache', type=Path)
    args = parser.parse_args(); recipe = json.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    source = CompleteNavtrainScorerScenes(recipe['teacher_registry'], recipe['features'],
                                        recipe['student_bank'], recipe['generator_checkpoint'],
                                        generator_step=recipe.get('generator_checkpoint_step', recipe.get('source_generator_updates', 60000)))
    tokens = source.tokens
    fields = {}; required = 0; reused = []
    if args.reuse_observed_cache:
        previous = json.loads((args.reuse_observed_cache / 'metadata.json').read_text())
        if (previous['state'] != 'complete' or previous['tokens'] != tokens
                or Path(previous['features']).resolve() != Path(recipe['features']).resolve()):
            raise ValueError('observed-memory reuse requires the same ordered scenes and frozen feature source')
        fields = {key: dict(previous['fields'][key]) for key in INPUT_KEYS}; reused = list(fields)
        first = label_row(tokens[0], source.sources.origin(tokens[0]), source.banks)
    else:
        first = source_row(tokens[0], source.sources.origin(tokens[0]), recipe['features'], source.banks)
    for key, value in first.items():
        array = storage_array(value)
        size = len(tokens) * array.nbytes; required += size
        fields[key] = dict(file=key+'.bin', shape=list(array.shape),
                           storage_dtype=array.dtype.str, torch_dtype=str(value.dtype), bytes=size)
    if shutil.disk_usage(args.cache).free < required + 5 * 1024**3:
        raise OSError(f'tensor cache needs {required} bytes plus 5GiB free space')
    metadata = dict(schema='qwendrive64_scorer_tensor_cache_v1', state='building',
                    hostname=socket.gethostname(), tokens=tokens,
                    origins=[source.sources.origin(token) for token in tokens],
                    features=recipe['features'], banks=source.banks,
                    generator_checkpoint=recipe['generator_checkpoint'], fields=fields,
                    bytes=sum(item['bytes'] for item in fields.values()),
                    new_storage_bytes=required, reused_observed_keys=reused,
                    observed_reuse_from=str(args.reuse_observed_cache) if args.reuse_observed_cache else None,
                    created_unix=time.time())
    source.close()
    for key, item in fields.items():
        if key in reused:
            os.link(args.reuse_observed_cache / item['file'], args.cache / item['file'])
        else:
            with (args.cache / item['file']).open('wb') as target:
                target.truncate(item['bytes'])
    write_json(args.cache / 'metadata.json', metadata)
    write_json(args.out / 'status.json', dict(state='building', scenes=len(tokens),
               bytes=required, cache=str(args.cache), workers=args.workers))
    started = time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(build_rows, str(args.cache), str(args.out), worker,
                                   len(tokens)*worker//args.workers,
                                   len(tokens)*(worker+1)//args.workers)
                       for worker in range(args.workers)]
            for future in as_completed(futures):
                print(json.dumps(future.result()), flush=True)
        metadata['state'] = 'complete'; metadata['completed_unix'] = time.time()
        write_json(args.cache / 'metadata.json', metadata)
        write_json(args.out / 'status.json', dict(state='complete', scenes=len(tokens),
                   bytes=required, cache=str(args.cache), seconds=time.monotonic()-started))
    except BaseException as error:
        write_json(args.out / 'status.json', dict(state='failed', error=repr(error), cache=str(args.cache)))
        raise


if __name__ == '__main__':
    main()
