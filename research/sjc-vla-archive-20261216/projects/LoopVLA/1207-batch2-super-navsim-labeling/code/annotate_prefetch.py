"""Overlap official Auto-labeling CPU preparation with single-scene GPU decoding."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import time

import torch

from annotate import CAMERAS, helper, load_sample, text_tasks


def prepare(model, row, input_dir):
    tick = time.monotonic()
    sample, source_paths = load_sample(row, input_dir)
    conditioning = text_tasks.summarize_auto_labeling_conditioning(sample)
    inputs = text_tasks.prepare_text_generation_inputs(sample, model.config, model.tokenizer, task='auto_labeling')
    return inputs, conditioning, source_paths, time.monotonic() - tick


def prefetch(model, rows, input_dir):
    """Queue one following scene on a CPU thread while decoding the current scene."""
    it = iter(rows)
    current = next(it, None)
    if current is None:
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='super-autolabel-cpu') as executor:
        prepare_row = partial(prepare, model, input_dir=input_dir)
        pending = executor.submit(prepare_row, current)
        for following in it:
            upcoming = executor.submit(prepare_row, following)
            yield current, pending
            current, pending = following, upcoming
        yield current, pending


def generate(model, row, prepared):
    inputs_cpu, conditioning, source_paths, _ = prepared
    inputs = helper.to_device(inputs_cpu, 'cuda:0')
    seed = int.from_bytes(sha256(row['token'].encode()).digest()[:4], 'big')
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
