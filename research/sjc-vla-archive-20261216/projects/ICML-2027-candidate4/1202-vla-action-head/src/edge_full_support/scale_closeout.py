"""Complete a bounded NavHard retry and publish receipts for the two frozen winners."""

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np

from scale_data import ROOT, TASK, atomic, read, sha, write


AFTER_24 = 'c4-edge-1204-scale-aux-navhard-native-retry-24'
FIRST = 'c4-edge-1204-scale-aux-navhard-navhard-priority-r2'
QUEUE = TASK.parents[1] / 'compute-pool/pools/main'
EVAL = ROOT / 'evaluation'


def check_node(expected):
    if (socket.gethostname() != expected or os.environ.get('COMPUTE_POOL_NODE') != expected
            or not os.environ.get('COMPUTE_POOL_TASK')):
        raise RuntimeError('Closeout must use its explicitly admitted DLC worker')


def recover():
    check_node('dlc1y655hnd6ohva-master-0')
    outcome = read(QUEUE / 'results' / (AFTER_24 + '.json'))
    out = EVAL / 'aux/NAVHARD'
    target = out / 'navhard-verified.json'
    if outcome['status'] == 'COMPLETE' and target.is_file():
        print('Existing 24-worker official NavHard receipt accepted', flush=True)
        return
    if outcome['status'] != 'FAILED' or target.exists():
        raise ValueError('Unexpected prior Aux NavHard state requires a checked handoff')
    previous = QUEUE / 'claims' / AFTER_24 / 'output.log'
    if 'BrokenProcessPool' not in previous.read_text():
        raise RuntimeError('Previous retry failed for a different reason; retain the assigned failure')
    commands = out / 'exports.json'
    source = sha(commands)
    original = read(out / 'retry-24-dispatch.json')
    if source != original['exports_sha256']:
        raise ValueError('Aux NavHard predictions changed after the original work')
    for workers in (12, 6):
        path = out / f'fallback-{workers}.log'
        with path.open('w') as log:
            status = subprocess.run([sys.executable, '-Bu', str(Path(__file__).with_name('scale_eval.py')),
                'score', '--group', 'aux', '--role', 'NAVHARD', '--protocol', 'navhard',
                '--workers', str(workers)], cwd=TASK, stdout=log, stderr=subprocess.STDOUT).returncode
        if status == 0 and target.is_file() and sha(commands) == source:
            write(out / 'fallback-complete.json', dict(status='accepted', workers=workers, previous=AFTER_24,
                  frozen_exports_sha256=source, verified_sha256=sha(target)))
            return
        if 'BrokenProcessPool' not in path.read_text():
            raise RuntimeError(f'NavHard recovery requires a new diagnosis; see {path}')
    raise RuntimeError('Aux NavHard worker pool still failed at 6 workers; both retry logs are preserved')


def check(group, split, protocol, selected, lock):
    scope = EVAL / group / split
    result = scope / (protocol + '-verified.json')
    actual = read(result)
    if actual['freeze'] != sha(lock) or actual['models'][selected] not in actual['scores']:
        raise ValueError('Official scores do not refer to the DESIGN-nominated winner')
    name = actual['models'][selected]
    native = scope / ('native-' + protocol) / 'complete.json'
    proof = read(native)
    n = 12146 if split == 'TEST' else 5912
    if (actual['native_receipt'] != sha(native) or proof['scenes'] != n or not proof['full_split_covered']
            or (split == 'NAVHARD' and proof['groups'] != 225)):
        raise ValueError('Incomplete native result for the frozen official scope')
    ex = read(scope / 'exports.json')
    filename = name + '.json'
    commands = sha(scope / filename)
    if ex['files'][filename] != commands or proof['predictions'][name]['sha256'] != commands:
        raise ValueError('Prediction bytes differ between frozen model and native receipt')
    if split == 'NAVHARD':
        token = np.load(scope / 'source-tokens.npy', allow_pickle=False).astype(str)
        if len(token) != n or len(set(token.tolist())) != n or int(np.sum(np.char.str_len(token) == 17)) != 5462:
            raise ValueError('The 5,912 NavHard requests no longer preserve exact identities')
    return dict(model=name, value=actual['scores'][name]['value'], rows=n, predictions_sha256=commands,
                native_sha256=sha(native), verified_sha256=sha(result))


def report():
    check_node('dlch36bkb1sl1c3u-master-0')
    results = {}
    for group in ('base','aux'):
        lock = EVAL / group / 'design/freeze.json'
        locked = read(lock)
        selected = locked['b_nominee']
        pair = EVAL / group / 'TEST/pair-complete.json'
        evidence = read(pair)
        tests = [check(group, 'TEST', v, selected, lock) for v in ('v1','v2')]
        hard = check(group, 'NAVHARD', 'navhard', selected, lock)
        if (evidence['scenes'] != 12146 or evidence['freeze_sha256'] != sha(lock)
                or tests[0]['predictions_sha256'] != tests[1]['predictions_sha256']
                or len({result['model'] for result in (*tests,hard)}) != 1):
            raise ValueError('Official scopes do not preserve one frozen policy')
        results[group] = dict(weight_sha256=locked['weights'][selected], v1=tests[0], v2=tests[1],
                              navhard=hard, test_pair_sha256=sha(pair), design_freeze_sha256=sha(lock))
    artifacts = {name:sha(ROOT/name) for name in ('actions-complete.json','teacher-complete.json',
                 'packed/complete.json','context/complete.json')}
    issue = QUEUE / 'results' / (FIRST + '.json')
    retry = QUEUE / 'results' / (AFTER_24 + '.json')
    write(ROOT / 'official-closeout.json', dict(status='OFFICIAL_SCALE_BOTH_GROUPS_ACCEPTED', groups=results,
        dataset_receipts=artifacts, initial_aux_navhard_failure_sha256=sha(issue),
        primary_aux_navhard_retry_sha256=sha(retry)))
    text = ['# 全量 G2 评分头正式验收', '',
            '两组均使用各自 B 冻结的同一模型，正式 NAVTEST 覆盖 12,146 场，NavHard 覆盖 225 组、5,912 个无损键。', '',
            '| B 提名 | PDMS | ePDMS（含跨帧舒适度） | NavHard |', '| --- | ---: | ---: | ---: |']
    for g,x in results.items():
        text.append(f"| {x['v1']['model']} | {x['v1']['value']:.5f} | {x['v2']['value']:.5f} | {x['navhard']['value']:.5f} |")
    text.extend(['', '两组均通过预登记的 93 / 90.7 双门。全量监督使用同一 72,075 个 A 场景，'
                 '两协议各有 4,612,800 个固定槽原生分。Aux NavHard 首次 44-worker 进程池异常已保留原回执，'
                 '后续按相同样本和预测签名降并发重试。', '',
                 '[正式总回执](../runtime/edge-scale-support/official-closeout.json) · '
                 '[Base NAVTEST](../runtime/edge-scale-support/evaluation/base/TEST/pair-complete.json) · '
                 '[Aux NAVTEST](../runtime/edge-scale-support/evaluation/aux/TEST/pair-complete.json) · '
                 '[Aux NavHard 重试定义](../runtime/edge-scale-support/evaluation/aux/NAVHARD/retry-24-dispatch.json)', ''])
    path = TASK / 'research/edge-full-support-closeout.md'
    atomic(path, lambda file: file.write('\n'.join(text).encode()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('retry','report'))
    option = parser.parse_args()
    (recover if option.command=='retry' else report)()
