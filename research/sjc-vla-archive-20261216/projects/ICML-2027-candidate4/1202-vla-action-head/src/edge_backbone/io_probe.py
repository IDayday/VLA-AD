"""Compare bounded decoded-JPEG retention on identical real Edge observations."""

import argparse
from collections import OrderedDict
from functools import lru_cache
import hashlib
from pathlib import Path
from statistics import median
from time import monotonic

import numpy as np

from extract import ORIGINAL, RUNTIME, read, save


class RecentImages(OrderedDict):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        if len(self) > self.limit:
            self.popitem(last=False)


def samples():
    # Select consecutive cases from standard training logs to match the remaining per-log work.
    source = ORIGINAL / 'TRAIN'
    output = []
    for name in ('chunk00000.json', 'chunk00120.json'):
        examples = read(source / name)
        logs = {r['raw_path'] for r in examples}
        selected = max(sorted(logs), key=lambda p: sum(r['raw_path'] == p for r in examples))
        rows = sorted((r for r in examples if r['raw_path'] == selected), key=lambda r: r['frame_index'])
        if len(rows) < 10:
            raise RuntimeError('Too few contiguous eligible source observations')
        output.extend(rows[:12])
    if len({r['token'] for r in output}) != len(output):
        raise ValueError('Duplicate true tokens in the I/O timing probe')
    return output


def attach(variant, model, limit):
    if variant == 'release':
        infer = model.archived.infer
        original = infer.rgb
        if limit:
            infer.rgb = lru_cache(limit)(original.__wrapped__)
        else:
            original.cache_clear()
        return lambda: setattr(infer, 'rgb', original)

    import navsim_data

    original = navsim_data.image_at
    if limit:
        retained = RecentImages(limit)
        last_root = None

        def image_at(root, views, camera, wide, cache):
            nonlocal last_root
            if last_root != root:
                retained.clear()
                last_root = root
            return original(root, views, camera, wide, retained)

        navsim_data.image_at = image_at
    return lambda: setattr(navsim_data, 'image_at', original)


def packet_sha(prepared):
    pack, cameras, times = prepared
    fields = [cameras, times]
    fields += [pack['tokenized_data'][key].numpy() for key in sorted(pack['tokenized_data'])]
    fields += [pack[key].numpy() for key in sorted(pack) if key != 'tokenized_data']
    checksum = hashlib.sha256()
    for field in fields:
        checksum.update(np.ascontiguousarray(field))
    return checksum.hexdigest()


def feature_sha(model, prepared):
    h = hashlib.sha256()
    for value in model.forward(prepared).values():
        h.update(np.ascontiguousarray(value))
    return h.hexdigest()


def measure(variant, model, rows, limit):
    from PIL import Image

    images = 0
    original_open = Image.open

    def counted(*args, **kwargs):
        nonlocal images
        images += 1
        return original_open(*args, **kwargs)

    restore = attach(variant, model, limit)
    Image.open = counted
    spent, packet, hidden = [], {}, {}
    try:
        for i, row in enumerate(rows):
            start = monotonic()
            prepared = model.prepare(row)
            spent.append(monotonic() - start)
            if i % 4 == 0:
                packet[row['token']] = packet_sha(prepared)
                hidden[row['token']] = feature_sha(model, prepared)
    finally:
        restore()
        Image.open = original_open
    return dict(cache_capacity=limit, image_decodes=images, total_prepare_s=sum(spent),
                median_prepare_s=median(spent), prepared_tensor_sha256=packet, feature_arrays_sha256=hidden)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('release', 'sft-g2'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.variant == 'release':
        from model import EdgeFeatures
        model = EdgeFeatures()
    else:
        from sft import SFTFeatures
        model = SFTFeatures()
    rows = samples()
    model.forward(model.prepare(rows[0]))
    outcomes = []
    for n in (0, 128, 128, 0):
        item = measure(args.variant, model, rows, n)
        if outcomes:
            for key in ('prepared_tensor_sha256', 'feature_arrays_sha256'):
                if item[key] != outcomes[0][key]:
                    raise RuntimeError(f'Decoded-JPEG reuse changed {key}')
        outcomes.append(item)
        print(args.variant, n, item['image_decodes'], item['total_prepare_s'], flush=True)
    root = RUNTIME / 'jpeg-io-probe'
    root.mkdir(exist_ok=True)
    save(root / f'{args.variant}.json', dict(status='accepted-bitwise', token=[r['token'] for r in rows],
         foreground_device=str(torch.cuda.get_device_properties(0).uuid), per_rank_decoded_image_limit=128,
         source_description='two contiguous real standard NAVSIM TRAIN logs', passes=outcomes))


if __name__ == '__main__':
    main()
