"""Replay the frozen 344-case NAVTEST cohort with the selected Super overlays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from full_navtest import SEED, read, utc
from prepare import TASK, write_json
from sft_data import SFT

BASE = TASK / 'work/navtest-official-autolabel'
OUTPUT = TASK / 'work/navtest-sft-paired'
FINAL = SFT / 'evaluations/final-navtest'


def prepare():
    reference = BASE / 'planning-autolabel-review.jsonl'
    raw = reference.read_bytes()
    accepted = read(BASE / 'review-accepted.json')['complete_review_archive']
    assert hashlib.sha256(raw).hexdigest() == accepted['sha256']
    cohort = [json.loads(line) for line in raw.splitlines()]
    execution = read(FINAL / 'execution.json')
    assert read(SFT / 'accepted.json')['status'] == 'PASS'
    assert (execution['vlm'], execution['expert'], execution['seed']) == (
        read(SFT / 'vlm-train-r1/selection.json')['selected']['weights'],
        read(SFT / 'expert-train-r1/selection.json')['selected']['weights'], SEED)
    source = {row['token']: row for row in read(BASE / 'manifest.json')}
    cases = [source[row['token']] | {'audit_id': row['review']['audit_id']} for row in cohort]
    assert len({row['token'] for row in cases}) == len(cases) == accepted['rows'] == 344
    assert all(row['status'] == 'ready' for row in cases)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / 'manifest.json', {'rows': cases, 'vlm': execution['vlm'], 'expert': execution['expert'],
                                         'baseline_sha256': accepted['sha256']})


def generate(rows, output, smoke=False):
    import torch
    from alpamayo2_super import text_tasks
    from annotate import label, load_model, load_sample
    from sft_train import load_overlay

    output.mkdir(parents=True, exist_ok=True)
    pending = [row for row in rows if not (output / f"{row['token']}.json").is_file()]
    if not pending:
        return
    manifest = read(OUTPUT / 'manifest.json')
    torch.set_num_threads(1)
    model = load_model()
    if smoke:
        row = rows[0]
        replay = label(model, row, BASE / 'input')
        original = read(BASE / 'labels' / f"{row['token']}.json")
        write_json(OUTPUT / 'baseline-replay.json', {'token': row['token'],
                   'same_coc': replay['coc'] == original['coc'], 'same_raw': replay['raw_text'] == original['raw_text'],
                   'same_conditioning': replay['conditioning'] == original['conditioning']})
    load_overlay(model, Path(manifest['vlm']), 'vlm.')
    load_overlay(model, Path(manifest['expert']), 'expert.')
    official_parser = text_tasks.parse_auto_labeling_json
    attempts = []

    def capture_and_parse(raw):
        attempts.append(raw)
        return official_parser(raw)

    text_tasks.parse_auto_labeling_json = capture_and_parse
    for row in pending:
        token = row['token']
        started = time.monotonic()
        attempts.clear()
        status = 'PASS'
        try:
            annotation = label(model, row, BASE / 'input')
        except ValueError as error:
            if len(attempts) != 3:
                raise
            sample, paths = load_sample(row, BASE / 'input')
            annotation = {'token': token, 'conditioning': text_tasks.summarize_auto_labeling_conditioning(sample),
                          'camera_paths_by_frame': paths, 'generation_attempts': len(attempts),
                          'initial_seed': int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], 'big'),
                          'raw_attempts': attempts.copy(), 'error': str(error)}
            status = 'FORMAT_FAILED'
        original = read(BASE / 'labels' / f'{token}.json')
        if any(annotation[key] != original[key] for key in ('conditioning', 'camera_paths_by_frame')):
            raise ValueError(f'Auto-labeling inputs changed for {token}')
        write_json(output / f'{token}.json', {'token': token, 'audit_id': row['audit_id'], 'status': status,
                   'annotation': annotation, 'seconds': time.monotonic() - started})
        print(row['audit_id'], token, status, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'smoke', 'pool', 'rank'))
    parser.add_argument('--rank', type=int)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if args.mode == 'prepare':
        return prepare()
    rows = read(OUTPUT / 'manifest.json')['rows']
    if args.mode == 'smoke':
        return generate([r for r in rows if r['audit_id'] in (35, 40)], OUTPUT / 'smoke', smoke=True)
    if not 0 <= args.shard < args.shards:
        parser.error('A valid node shard is required')
    rows = rows[args.shard::args.shards]
    target = OUTPUT / 'samples'
    ranks = 16
    if args.mode == 'rank':
        time.sleep(0.4 * args.rank)
        return generate(rows[args.rank::ranks], target)

    from sft_eval import wait_children

    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices) != ranks or len(set(devices)) != ranks:
        raise ValueError('The paired run requires a 16-device allocation')
    children = []
    expected = {row['token'] for row in rows}
    for rank, device in enumerate(devices):
        command = [sys.executable, '-B', '-u', __file__, 'rank', '--rank', str(rank),
                   '--shard', str(args.shard), '--shards', str(args.shards)]
        with (OUTPUT / f'shard-{args.shard:02d}-rank-{rank:02d}.log').open('ab') as output:
            children.append(subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                             env=os.environ | {'CUDA_VISIBLE_DEVICES': device}))
    def completed():
        return {path.stem for path in target.glob('*.json')} & expected

    wait_children(children, lambda: [len(completed())], len(rows), 'paired_inference')
    if completed() != expected:
        raise ValueError('The generated cohort differs from the baseline')
    valid = sum(read(target / f'{token}.json')['status'] == 'PASS' for token in expected)
    write_json(OUTPUT / f'inference-shard-{args.shard:02d}.json', {'status': 'PASS', 'scenes': len(rows),
               'valid_labels': valid, 'format_failures': len(rows) - valid, 'time': utc()})


if __name__ == '__main__':
    main()
