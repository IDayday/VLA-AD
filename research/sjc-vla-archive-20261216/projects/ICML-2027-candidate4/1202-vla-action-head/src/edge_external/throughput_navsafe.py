"""Compare complete native NavSafe episodes in serial and on two lanes of one PPU."""

import argparse
import ast
import json
import os
from pathlib import Path
import signal
import subprocess
from time import monotonic, sleep

from navsafe_runner import HERE, ROOT, actions, read, sha, write


CASES = (('0027991369e05ab2', 'native-soft-mix'), ('2ee44628526e524c', 'winner'))


def usage():
    process = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                             text=True, capture_output=True, check=True, timeout=8)
    return tuple(map(int, process.stdout.splitlines()[0].split(',')))


def run(root, phase, cases, timeout):
    jobs = []
    start = monotonic()
    peak = 0
    try:
        for token, arm in cases:
            out = root / phase / token
            out.mkdir(parents=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', NAVSAFE_PPU_SCENE=token, EDGE_NAVSAFE_ENGINEERING='0',
                       EDGE_NAVSAFE_CACHE=str(out / 'cache'), EDGE_NAVSAFE_THROUGHPUT_CAMERA_TRACE=str(out / 'frames.jsonl'))
            with (out / 'run.log').open('x') as stream:
                jobs.append((out, subprocess.Popen([HERE / 'throughput_navsafe.sh', token, out, arm], env=env,
                                                  stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)))
        while True:
            peak = max(peak, usage()[0])
            statuses = [process.poll() for _, process in jobs]
            if any(status not in (None, 0) for status in statuses):
                raise RuntimeError(f'Native NavSafe launcher failed: {[(str(path), p.poll()) for path, p in jobs]}')
            if all(status == 0 for status in statuses):
                result = {'seconds': monotonic() - start, 'peak_used_mib': peak, 'cases': list(cases)}
                print(phase, result, flush=True)
                return result
            if monotonic() > timeout:
                raise TimeoutError(f'Bounded NavSafe accelerator experiment ended during {phase}')
            sleep(2)
    finally:
        for _, process in jobs:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compare(one, two, token, arm):
    first, second = [actions(path, False) for path in (one, two)]
    traces = [rows(path / 'policy.jsonl') for path in (one, two)]
    cameras = [rows(path / 'frames.jsonl') for path in (one, two)]
    scores = []
    for path in (one, two):
        native = read(path / 'navsafe_metrics.json')
        if Path(native.pop('source')).resolve() != path.resolve():
            raise ValueError(f'NavSafe evaluator reports a different output directory: {path}')
        scores.append(native)
    for trace in traces:
        for plan in trace:
            plan.pop('elapsed_s')
            if len(plan['observation']['capture_sha256']) != 22:
                raise ValueError(f'Missing every-decision real capture proof on {token}')
    if any(score['status'] != 'scored' or score['scenario']['token'] != token for score in scores):
        raise ValueError(f'Missing a fully scored source episode on {token}')
    if any(len(frames) < 2 or any(len(frame['bgr_sha256']) != 5 for frame in frames) for frames in cameras):
        raise ValueError(f'Missing every-frame calibrated camera proof on {token}')
    result = {'token': token, 'arm': arm, 'scene': scores[0]['scenario'], 'native_frames': scores[0]['frames'],
              'termination': scores[0]['termination'], 'score': scores[0]['metrics'], 'camera_steps': len(cameras[0]),
              'decisions': first['decisions'], 'same_frames': cameras[0] == cameras[1], 'same_policy': traces[0] == traces[1],
              'same_handoff': first['first'] == second['first'], 'same_native': scores[0] == scores[1],
              'same_evaluator_plan_records': read(one / 'plan_records.json') == read(two / 'plan_records.json'),
              'same_physics': all(sha(one / name) == sha(two / name) for name in ('trajectory.npy', 'vehicle_states.npy')),
              'outputs': {mode: {name: sha(path / name) for name in ('frames.jsonl', 'policy.jsonl', 'navsafe_metrics.json',
                           'plan_records.json', 'trajectory.npy', 'vehicle_states.npy')} for mode, path in (('serial', one), ('dual', two))}}
    return result


def complete(root, serial, parallel):
    comparisons = [compare(root / 'serial' / token, root / 'dual' / token, token, arm) for token, arm in CASES]
    equal = all(all(value for name, value in result.items() if name.startswith('same_')) for result in comparisons)
    speedup = sum(row['seconds'] for row in serial) / parallel['seconds']
    write(root / 'comparison.json', {'same_all': equal, 'speedup': speedup, 'comparisons': comparisons,
                                     'serial': serial, 'dual': parallel, 'freeze_sha256': sha(ROOT / 'freeze.json')})
    print(root / 'comparison.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--minutes', type=int, default=29)
    parser.add_argument('--compare-only', action='store_true')
    parser.add_argument('--reuse-serial', metavar='PREVIOUS_RUN')
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.minutes < 1:
        raise ValueError('Use a task-local run name and positive deadline')
    root = ROOT / args.name
    if args.compare_only:
        measurements = root / 'measurements.json'
        if measurements.is_file():
            data = read(measurements)
        else:
            log = (ROOT / f'{args.name}.launch.log').read_text().splitlines()
            parsed = [(phase, ast.literal_eval(line.removeprefix(phase + ' ')))
                      for line in log for phase in ('serial', 'dual') if line.startswith(phase + ' {')]
            if [phase for phase, _ in parsed] != ['serial', 'serial', 'dual']:
                raise ValueError('Incomplete measured serial and dual phases')
            data = {'serial': [parsed[0][1], parsed[1][1]], 'dual': parsed[2][1]}
            write(measurements, data)
        complete(root, data['serial'], data['dual'])
        return
    deadline = monotonic() + args.minutes * 60
    used, total = usage()
    if used > 2048 or total < 48000:
        raise ValueError('Reserve an empty DSW PPU with at least 48 GB for this test')
    root.mkdir()
    if args.reuse_serial:
        if Path(args.reuse_serial).name != args.reuse_serial:
            raise ValueError('Reuse a task-local serial witness folder')
        earlier = ROOT / args.reuse_serial
        log = (ROOT / f'{args.reuse_serial}.launch.log').read_text().splitlines()
        serial = [ast.literal_eval(line.removeprefix('serial ')) for line in log if line.startswith('serial {')]
        if [row['cases'] for row in serial] != [[case] for case in CASES] or any(
                not (earlier / 'serial' / token / 'navsafe_metrics.json').is_file() for token, _ in CASES):
            raise ValueError('Require both completed serial native runs with their original timings')
        (root / 'serial').symlink_to(earlier / 'serial', target_is_directory=True)
        write(root / 'serial-provenance.json', {'source': str(earlier / 'serial'),
              'serial_native_score_sha256': {token: sha(earlier / 'serial' / token / 'navsafe_metrics.json') for token, _ in CASES},
              'original_measured_wall_seconds': [row['seconds'] for row in serial],
              'source_log_sha256': sha(ROOT / f'{args.reuse_serial}.launch.log')})
    else:
        serial = [run(root, 'serial', [case], deadline) for case in CASES]
    parallel = run(root, 'dual', CASES, deadline)
    write(root / 'measurements.json', {'serial': serial, 'dual': parallel})
    complete(root, serial, parallel)


if __name__ == '__main__':
    main()
