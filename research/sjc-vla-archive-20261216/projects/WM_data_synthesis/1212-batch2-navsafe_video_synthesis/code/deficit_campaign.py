"""Run finite, resumable CPU-only deficit searches with one score receipt per proposal."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess

from geometry import save_json
from prepare_inputs import TASK


def run_job(root, windows, code, quota, args):
    target = root / 'geometry' / code
    target.mkdir(parents=True, exist_ok=True)
    source = windows / f'{code}.jsonl'
    with (root / f'{code}.log').open('a') as log:
        def run(*params):
            subprocess.run(['bash', 'code/run.sh', *map(str,params)], cwd=TASK, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        reserved = ['--exclude-reserved', args.exclude_reserved.resolve(), '--allow-close-cross-category'] if args.exclude_reserved else []
        run('scan_windows', '--category', code, '--source', source, '--workers', 1, '--out', target,
            '--seed', args.seed, '--quota', quota, '--attempts', args.attempts, '--ranked','--start',args.start,
            '--alternatives', args.alternatives, '--recover-straight-route', *reserved)
        destination = root/'native'/f'{code}.json'
        run('native_eval', target/f'{code}.json', destination)
    summary = json.loads((target/f'{code}-summary.json').read_text())
    accepted = json.loads(destination.read_text())
    rescued = sum('alternative' in case for case in accepted)
    return dict(summary, native=len(accepted), native_rescued=rescued, native_baseline=len(accepted)-rescued)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('windows', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--category', action='append')
    parser.add_argument('--attempts', type=int, default=1500)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--quota', type=int, default=80)
    parser.add_argument('--alternatives', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=15123)
    parser.add_argument('--exclude-reserved',type=Path,help='recheck spacing against a newer allocation')
    args = parser.parse_args()
    root = args.output.resolve()
    (root/'native').mkdir(parents=True, exist_ok=True)
    windows = args.windows.resolve()
    context = json.loads((windows/'summary.json').read_text())
    codes = args.category or sorted(context, key=lambda c:-context[c]['missing'])
    if len(set(codes)) != len(codes) or not set(codes) <= context.keys():
        raise ValueError('Unexpected events in deficit scan')
    pending = set(codes)
    results = {}
    errors = {}

    def progress():
        status = 'SCREENING' if pending else ('FAILED' if errors else 'SCORED')
        save_json(root/'progress.json', dict(status=status, pending=sorted(pending), errors=errors, results=results,
                                             dlc_submitted=False))

    progress()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = {}
        for code in codes:
            quota = min(args.quota, max(12, 2*context[code]['missing']+12))
            jobs[executor.submit(run_job,root,windows,code,quota,args)] = code
        for job in as_completed(jobs):
            code = jobs[job]
            pending.remove(code)
            try:
                result = job.result()
                results[code] = result
                print(code, result['examined'], result['candidates'], result['native_baseline'],
                      result['native_rescued'], flush=True)
            except (subprocess.CalledProcessError, OSError, ValueError) as error:
                errors[code] = str(error)
                print(code, str(error), flush=True)
            progress()
    if errors:
        raise RuntimeError(f'Check failed category logs in {root}: {sorted(errors)}')


if __name__ == '__main__':
    main()
