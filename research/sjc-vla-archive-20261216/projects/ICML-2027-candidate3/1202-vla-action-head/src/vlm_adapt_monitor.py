"""Publish aggregate progress and verify native extraction coverage."""

import json
from pathlib import Path
import os
import sys
import time

from pack_labels import atomic_json
from vlm_adapt_data import Panel

sys.path.insert(0, '/mnt/workspace/compute-pool')
from poollib.monitor import progress


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def measure(directory, pids):
    receipts = []
    count = 0
    for rank, _ in enumerate(pids):
        path = directory / f'rank-{rank:02d}' / 'PASS.json'
        if path.exists():
            receipt = json.loads(path.read_text())
            receipts.append(receipt)
            count += len(receipt['identity']['indices'])
            continue
        log = directory / 'logs' / f'rank-{rank}.log'
        lines = [line for line in log.read_text().splitlines() if line.startswith('{"rank":')]
        if lines:
            count += json.loads(lines[-1])['completed']
    return count, receipts


def main():
    panel, destination, *pids = sys.argv[1:]
    directory = Path(destination)
    pids = list(map(int, pids))
    source = Panel(panel)
    start = time.monotonic()
    phase = f'vlm_adapt_extract_{panel}'
    total = len(source.tokens)
    while any(alive(pid) for pid in pids):
        count, _ = measure(directory, pids)
        if 'COMPUTE_POOL_RUN_DIR' in os.environ:
            progress(count, total, phase)
        time.sleep(10)
    count, receipts = measure(directory, pids)
    if len(receipts) != len(pids) or count != total:
        raise RuntimeError(f'{panel}: only {count} of {total} valid native records')
    observed = sorted(index for r in receipts for index in r['identity']['indices'])
    if observed != list(range(total)):
        raise ValueError(f'{panel}: duplicated or missing extraction rows')
    atomic_json(directory / 'PASS.json', {
        'status': 'PASS', 'panel': panel, 'rows': count, 'ranks': len(receipts),
        'wall_seconds': time.monotonic() - start, 'panel_sha256': source.panel_sha256,
        'rows_exact_with_original_corpus': sum(r['exact_prefix_rows'] for r in receipts),
        'max_original_corpus_prefix_abs_diff': max(r['max_original_corpus_prefix_abs_diff'] for r in receipts),
        'peak_device_bytes_per_rank': [r['peak_device_bytes'] for r in receipts],
        'anchor_source_bf16_raw_bits': True,
    })
    if 'COMPUTE_POOL_RUN_DIR' in os.environ:
        progress(count, total, phase)


if __name__ == '__main__':
    main()
