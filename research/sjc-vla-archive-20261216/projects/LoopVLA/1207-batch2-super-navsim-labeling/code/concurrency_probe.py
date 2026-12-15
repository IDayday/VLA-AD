"""Measure exact NAVTEST concurrency with one resident copy of Alpamayo 2 Super."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
import json
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import pad

from alpamayo2_super import helper
from plan_probe import OUTPUT, model_inputs, pack_trajectory, predict_case
from prepare import write_json


def prefetch(model, processor, cases):
    """Keep at most one following scene prepared on a CPU worker."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='super-vision-prep') as worker:
        prepare = partial(model_inputs, model, processor, device='cpu')
        iterator = iter(cases)
        current = next(iterator, None)
        if current is None:
            return
        pending = worker.submit(prepare, current)
        for following in iterator:
            next_pending = worker.submit(prepare, following)
            yield current, pending
            current, pending = following, next_pending
        yield current, pending


class PerSceneSampling:
    """Keep the stock CUDA seed and single-scene RNG calls for each batch lane."""

    def __init__(self, size, seed):
        self.generators = [torch.Generator(device='cuda').manual_seed(seed) for _ in range(size)]
        self.finished = [False] * size
        self.multinomial = torch.multinomial
        self.randn = torch.randn

    def sample(self, stop, probabilities, num_samples):
        choices = []
        ended = stop.eos_found.tolist() if stop.eos_found is not None else [False] * len(self.generators)
        for i, (generator, frozen) in enumerate(zip(self.generators, self.finished, strict=True)):
            if frozen:
                choices.append(torch.zeros((1, 1), device=probabilities.device, dtype=torch.long))
            else:
                choices.append(self.multinomial(probabilities[i:i + 1], num_samples, generator=generator))
            # NVIDIA's StopAfterEOS takes one further sampling draw before returning True.
            self.finished[i] = ended[i]
        return torch.cat(choices)

    def noise(self, batch_size, *dims, **kwargs):
        if batch_size != len(self.generators):
            raise ValueError('Unexpected diffusion batch size')
        return torch.cat([self.randn(1, *dims, generator=gen, **kwargs) for gen in self.generators])


def batch_predict(model, processor, cases, seed):
    tick = time.monotonic()
    parts = [model_inputs(model, processor, case, device='cpu') for case in cases]
    tokens = [part['tokenized_data'] for part in parts]
    width = max(row['input_ids'].shape[-1] for row in tokens)
    collated = {}
    for field in tokens[0]:
        values = [row[field] for row in tokens]
        if field in ('input_ids', 'attention_mask', 'token_type_ids'):
            fill = model.tokenizer.pad_token_id if field == 'input_ids' else 0
            values = [pad(value, (width - value.shape[-1], 0), value=fill) for value in values]
        elif field not in ('image_grid_thw', 'pixel_values'):
            raise ValueError(f'Unknown tokenized batch field {field}')
        collated[field] = torch.cat(values)
    batch = {'tokenized_data': collated}
    for key in ('ego_history_xyz', 'ego_history_rot'):
        batch[key] = torch.cat([part[key] for part in parts])
    batch = helper.to_device(batch, 'cuda:0')
    rng = PerSceneSampling(len(cases), seed)
    generate = model._generate_with_shared_prefill
    diffusion = model.expert.diffusion.sample

    def generated(*args, **kwargs):
        stop, = kwargs['stopping_criteria']
        with patch.object(torch, 'multinomial', partial(rng.sample, stop)):
            return generate(*args, **kwargs)

    def action(*args, **kwargs):
        with patch.object(torch, 'randn', rng.noise):
            return diffusion(*args, **kwargs)

    with ExitStack() as patches:
        patches.enter_context(patch.object(model, '_generate_with_shared_prefill', generated))
        patches.enter_context(patch.object(model.expert.diffusion, 'sample', action))
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            xyz, rotations, _, extra = model.sample_trajectories_from_data(batch, return_extra=True)
    elapsed = time.monotonic() - tick
    return [pack_trajectory(case, seed, xyz[i, 0, 0], rotations[i, 0, 0], extra['cot'][i, 0, 0], elapsed / len(cases))
            for i, case in enumerate(cases)]


def compare(reference, output):
    assert [r['token'] for r in reference] == [r['token'] for r in output]
    differences = [float(np.max(np.abs(np.asarray(a['plans']) - np.asarray(b['plans']))))
                   for a, b in zip(reference, output, strict=True)]
    text_matches = sum(a['cot'] == b['cot'] for a, b in zip(reference, output, strict=True))
    return {'scenes': len(output), 'identical_trajectories': sum(value == 0 for value in differences),
            'coincident_cot': text_matches, 'max_abs_waypoint_error': max(differences),
            'per_scene_errors': dict(zip([r['token'] for r in output], differences, strict=True))}


def run(model, processor, seed, run_dir):
    box = run_dir / 'concurrency-check'
    box.mkdir(exist_ok=True)
    cases = json.loads((OUTPUT / 'cohort.json').read_text())
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    completed = [case for case in manifest[1:12] if (run_dir / 'predictions' / f"{case['token']}.json").exists()]
    probe_tokens = {case['token'] for case in cases}
    cases += [case for case in completed if case['token'] not in probe_tokens][:8]
    write_json(box / 'cohort.json', cases)
    weights = torch.cuda.memory_allocated()
    predict_case(model, processor, cases[0], seed)
    torch.cuda.synchronize()
    start = time.monotonic()
    reference = [predict_case(model, processor, case, seed) for case in cases]
    torch.cuda.synchronize()
    baseline = time.monotonic() - start
    write_json(box / 'serial.json', reference)
    start = time.monotonic()
    prefetched = [predict_case(model, processor, case, seed, prepared=future.result())
                  for case, future in prefetch(model, processor, cases)]
    torch.cuda.synchronize()
    prefetch_time = time.monotonic() - start
    write_json(box / 'prefetch.json', prefetched)
    receipt = {'weights_allocated_bytes': weights, 'device_bytes': torch.cuda.get_device_properties(0).total_memory,
               'serial_seconds': baseline, 'prefetch_seconds': prefetch_time,
               'prefetch_gain': baseline / prefetch_time, 'prefetch_parity': compare(reference, prefetched)}
    write_json(box / 'gpu-progress.json', receipt)
    print(f'NAVTEST prefetch {len(cases)} scenes: {baseline:.2f}s -> {prefetch_time:.2f}s', flush=True)
    try:
        torch.cuda.reset_peak_memory_stats()
        # Start with adjacent pairs. Extend the same comparison before selecting batch inference.
        batch_cases = cases[:8]
        start = time.monotonic()
        batched = [row for i in range(0, len(batch_cases), 2)
                   for row in batch_predict(model, processor, batch_cases[i:i + 2], seed)]
        preliminary = compare(reference[:len(batched)], batched)
        if (preliminary['identical_trajectories'] == len(batched)
                and preliminary['coincident_cot'] == len(batched)):
            batch_cases = cases[:len(cases) // 2 * 2]
            for i in range(len(batched), len(batch_cases), 2):
                batched.extend(batch_predict(model, processor, batch_cases[i:i + 2], seed))
        batch_ref = reference[:len(batched)]
        torch.cuda.synchronize()
        receipt['batch2_seconds'] = time.monotonic() - start
        receipt['batch2_serial_seconds'] = sum(item['seconds'] for item in batch_ref)
        receipt['batch2_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        receipt['batch2_parity'] = compare(batch_ref, batched)
        receipt['batch2_gain'] = receipt['batch2_serial_seconds'] / receipt['batch2_seconds']
        write_json(box / 'batch2.json', batched)
    except (RuntimeError, ValueError, IndexError) as error:
        receipt['batch2_error'] = f'{type(error).__name__}: {error}'
        torch.cuda.empty_cache()
    write_json(box / 'gpu.json', receipt)
    print(receipt, flush=True)
    return receipt
