"""Pair the stock and prefetched official labelers on real NAVTRAIN samples."""
from collections import defaultdict
from functools import partial
import json
import time

import torch

import annotate
from annotate_prefetch import generate, prefetch
from train_autolabel import INPUT, ROOT, digest, frozen, utc_now, validate_label, write

OUT = ROOT / 'prefetch-probe'


def choose():
    _, pending = frozen()
    logs = defaultdict(list)
    for row in pending[2401:]:
        logs[row['log_name']].append(row)
    choices = sorted(logs)
    groups = []
    for i in range(13):
        rows = logs[choices[(i + 1) * len(choices) // 14]]
        start = len(rows) // 2
        groups.append(rows[start - 1:start + 1])
    warmup, *pairs = groups
    return warmup, [sum(pairs[:6], []), sum(pairs[6:], [])]


def measure(model, rows, mode):
    print(f'{utc_now()} {mode} begin {len(rows)} scenes', flush=True)
    records = []
    if mode == 'serial':
        iterable = ((row, None) for row in rows)
    else:
        iterable = prefetch(model, rows, INPUT)
    torch.cuda.synchronize()
    start = time.monotonic()
    for row, future in iterable:
        tick = time.monotonic()
        if future is None:
            label = annotate.label(model, row, INPUT)
            cpu_wait = prep = None
        else:
            prepared = future.result()
            cpu_wait = time.monotonic() - tick
            prep = prepared[-1]
            label = generate(model, row, prepared)
        torch.cuda.synchronize()
        validate_label(label, row)
        records.append({'label': label, 'seconds': time.monotonic() - tick,
                        'prepare_s': prep, 'wait_s': cpu_wait})
        print(f"{mode} {len(records)}/{len(rows)} {row['token']} {records[-1]['seconds']:.3f}s", flush=True)
    elapsed = time.monotonic() - start
    return {'mode': mode, 'seconds': elapsed, 'records': records}


def main():
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise RuntimeError('Expected one PPU-ZW810E for matched inference')
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    OUT.mkdir(exist_ok=True)
    warmup, groups = choose()
    write(OUT / 'manifest.json', {'warmup': warmup, 'groups': groups})
    model = annotate.load_model()
    stock = partial(annotate.label, model, input_dir=INPUT)
    for row in warmup:
        stock(row)
    measure(model, warmup[-1:], 'prefetch')
    outcomes = []
    mismatches = []
    for index, (rows, modes) in enumerate(zip(groups, (('serial', 'prefetch'), ('prefetch', 'serial')), strict=True), 1):
        results = {}
        for mode in modes:
            results[mode] = measure(model, rows, mode)
            write(OUT / f'group-{index}-{mode}.json', results[mode])
        for a, b in zip(results['serial']['records'], results['prefetch']['records'], strict=True):
            serial, candidate = a['label'], b['label']
            if serial != candidate:
                mismatches.append({'token': serial['token'], 'fields': sorted(k for k in serial if serial[k] != candidate.get(k))})
        outcomes.append({mode: results[mode]['seconds'] for mode in modes})
    serial_seconds = sum(group['serial'] for group in outcomes)
    prefetch_seconds = sum(group['prefetch'] for group in outcomes)
    receipt = {
        'status': 'PASS' if not mismatches and serial_seconds > prefetch_seconds else 'NO_SWITCH',
        'time': utc_now(), 'samples': sum(map(len, groups)), 'groups': outcomes, 'mismatches': mismatches,
        'serial_seconds': serial_seconds, 'prefetch_seconds': prefetch_seconds,
        'speedup_pct': 100 * (serial_seconds / prefetch_seconds - 1),
        'manifest_sha256': digest(OUT / 'manifest.json'),
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
    }
    write(OUT / 'receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
