"""Archive native sparse token states of the approved adaptation panels."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from vlm_prefix import WEIGHT_SHA256, configure_runtime


def extract(panel, output, rank, world, device):
    import torch

    from vlm_adapt import NativeTrace, SCHEMA
    from vlm_adapt_data import Panel
    from vlm_extract import file_digest, checked_document

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = Panel(panel)
    indices = source.local_rows(world, rank)
    destination = output / f'rank-{rank:02d}'
    identity = {
        'panel': panel, 'manifest_sha256': source.manifest_sha256, 'panel_sha256': source.panel_sha256,
        'weight_sha256': WEIGHT_SHA256, 'rank': rank, 'world': world,
        'indices': indices.tolist(), 'tokens': [source.tokens[i] for i in indices],
        'source_sha256': {name: file_digest(Path(__file__).with_name(name)) for
                          name in ('vlm_adapt.py', 'vlm_adapt_data.py', 'vlm_adapt_extract.py', 'vlm_prefix.py', 'vlm_extract.py')},
        'torch': str(torch.__version__),
    }
    if destination.exists():
        if json.loads((destination / 'PASS.json').read_text())['identity'] != identity:
            raise ValueError(f'Previously published rank has another identity: {destination}')
        return
    output.mkdir(parents=True, exist_ok=True)
    model = NativeTrace(device)
    temporary = Path(tempfile.mkdtemp(dir=output, prefix=f'.{destination.name}.'))
    start = time.monotonic()
    try:
        arrays = {
            name: np.lib.format.open_memmap(temporary / f'{name}.npy', mode='w+', dtype=dtype, shape=(len(indices), *shape))
            for name, (shape, dtype) in SCHEMA.items()
        }
        reference, aux = source.baseline_features(indices)
        max_difference = 0.
        n_equal = 0
        shapes = set()
        for offset, index in enumerate(indices):
            image, states = source.inputs(index)
            values, details = model.encode(image, states)
            for name, array in arrays.items():
                array[offset] = values[name]
            if not np.isfinite(values['base']).all() or not np.array_equal(values['aux'], aux[offset]):
                raise ValueError(f'Observation does not agree with the existing corpus: {source.tokens[index]}')
            frozen = values['base'].astype(np.float16)
            max_difference = max(max_difference, float(np.abs(reference[offset].astype(np.float32) - frozen).max()))
            n_equal += int(np.array_equal(reference[offset], frozen))
            shapes.add((details['sequence'], details['image_tokens'], details['text_tokens'], *details['layout']))
            if (offset + 1) % 32 == 0:
                print(json.dumps({'rank': rank, 'completed': offset+1, 'total': len(indices),
                                  'seconds': time.monotonic()-start}), flush=True)
        for array in arrays.values():
            array.flush()
        checked_document(temporary / 'PASS.json', {
            'status': 'PASS', 'identity': identity, 'seconds': time.monotonic()-start,
            'observed_shapes': sorted(shapes), 'max_original_corpus_prefix_abs_diff': max_difference,
            'exact_prefix_rows': n_equal, 'peak_device_bytes': torch.cuda.max_memory_allocated(),
        })
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--rank', type=int, required=True)
    p.add_argument('--world', type=int, default=16)
    args = p.parse_args()
    configure_runtime(args.output / 'runtime' / f'rank-{args.rank:02d}')
    extract(args.panel, args.output, args.rank, args.world, args.device)


if __name__ == '__main__':
    main()
