"""Continue a native NavSafe campaign after a simulator wall-clock expiry."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import navsafe_eval as native
from source import HOME, ORIGINAL, read, write


UNFINISHED = 'ac01c31d1a5a5ed2'
FAILED = ORIGINAL / 'runtime/edge-external/dlc-dec07-production/results/c4-dec07-scale-navsafe-gate-new-1.json'


def first_gate_pairs():
    source = read(native.ROOT / 'freeze.json')
    arms = native.few_arguments()
    if read(FAILED)['status'] != 'FAILED' or len(source['gate_tokens']) != 16:
        raise ValueError('Expected the first real 16-card gate attempt')
    if any(native.baseline.sha(path) != sha256 for path, sha256 in source['sources_sha256'].items()):
        raise ValueError('The renderer or fixed source policy changed')
    root = native.ROOT / 'gate/episodes'
    checked = {}
    for token in source['gate_tokens']:
        if token == UNFINISHED:
            continue
        observed = []
        for role in arms:
            accepted = root / token / role / 'accepted.json'
            data = read(accepted)
            run = Path(data['run'])
            raw = run / 'navsafe_metrics.json'
            if (data['state'] != 'SCORED' or data['metric_sha256'] != native.baseline.sha(raw)
                    or data['freeze_sha256'] != native.baseline.sha(native.ROOT / 'freeze.json')
                    or data['observed'] != native.baseline.actions(run, False)):
                raise ValueError(f'Cannot reuse the verified simulator episode {token}/{role}')
            observed.append(data['observed']['first'])
        if observed[0] != observed[1]:
            raise ValueError(f'Unexpected first history for {token}')
        checked[token] = 2
    missing_trace = root / UNFINISHED / arms[0] / 'attempt-00/policy.jsonl'
    with missing_trace.open() as stream:
        frames = [json.loads(row)['frame'] for row in stream]
    if len(checked) != 15 or max(frames) < 1000:
        raise ValueError('The first attempt must establish the working native setup and timeout case')
    return checked, max(frames)


def check_readiness():
    checked, progress = first_gate_pairs()
    write(native.ROOT/'production-readiness.json', {'status':'NATIVE_SETUP_VERIFIED_LONG_CASE_RECOVERY_REQUIRED',
          'real_16_card_gate_attempt':str(FAILED), 'retained_complete_pairs':checked,
          'remaining_gate_case':UNFINISHED, 'actual_frame_before_wall_expiry':progress,
          'freeze_sha256':native.baseline.sha(native.ROOT/'freeze.json')})


def run():
    launch = native.invoke

    def with_wall_budget(command, **kwargs):
        if kwargs.get('timeout') != 3600:
            raise ValueError('Unexpected native simulator launch timeout')
        kwargs['timeout'] = 14400
        return launch(command, **kwargs)

    native.invoke = with_wall_budget
    if sys.argv[1] == 'repair-gate':
        first_gate_pairs()
        original = native.baseline.run_lane
        devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
        if len(devices) != 16 or len(set(devices)) != 16:
            raise ValueError('Replay the unfinished pair on the assigned real 16-card node')

        def repair_pair(slot, device, rows, arms, root, engineering):
            if len(rows) != 1 or rows[0]['token'] != UNFINISHED:
                return original(slot, device, rows, arms, root, engineering)
            if len(arms) != 2 or engineering:
                raise ValueError('Both frozen policies must complete the same missing case')
            # The other 15 lanes only verify their existing receipts. The missing policies can run in parallel.
            with ThreadPoolExecutor(2) as pool:
                left = pool.submit(native.baseline.settle, root, rows[0], arms[0], device, slot, False)
                right = pool.submit(native.baseline.settle, root, rows[0], arms[1], devices[(slot+1)%16], 16+slot, False)
                a, b = left.result(), right.result()
            if a['observed']['first'] != b['observed']['first']:
                raise ValueError('Recovered gate did not have a common initial observation')

        native.baseline.run_lane = repair_pair
        sys.argv[1] = 'gate'
    native.runner()


if __name__ == '__main__':
    if sys.argv[1] == 'check-readiness':
        check_readiness()
    else:
        run()
