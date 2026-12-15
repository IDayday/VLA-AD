"""Run the unchanged semantic check on disjoint ranges and preserve its saved prefix."""
import argparse
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from common import TASK, digest, emit, lines, read, save_json
import shard_qa_resume


def semantic(cases, render, receipt, threads, processes):
    cases, render, receipt = Path(cases), Path(render), Path(receipt)
    rows = read(cases)
    prefix_path = receipt.with_suffix('.parts.jsonl')
    context = dict(selection_sha256=digest(cases), render=str(render.resolve(strict=True)),
                   model='/mnt/LLM_weight/openai/clip-vit-large-patch14')
    script = TASK / 'code/phase3/semantic_check.py'
    expected = dict(context, script=digest(script))
    if prefix_path.exists() and read(prefix_path.with_suffix('.config.json')) != expected:
        raise ValueError('Saved semantic results do not match the labels and code')
    prefix = list(lines(prefix_path)) if prefix_path.exists() else []
    ids = [row['sample_id'] for row in rows]
    if [row['sample_id'] for row in prefix] != ids[:len(prefix)]:
        raise ValueError('Saved semantic results are not the original prefix')
    saved = len(prefix)
    suffix = rows[saved:]
    output = receipt.with_suffix('.parallel')
    output.mkdir(parents=True, exist_ok=True)
    spec_path = output / 'ranges.json'
    # A retry uses the same partition and therefore the same child checkpoints.
    ranges = [suffix[i::processes] for i in range(processes)]
    ranges = [part for part in ranges if part]
    spec = dict(expected, prefix=saved, threads=threads, processes=processes,
                ranges=[[row['sample_id'] for row in part] for part in ranges])
    if spec_path.exists() and read(spec_path) != spec:
        raise ValueError('Parallel semantic ranges changed during retry')
    save_json(spec_path, spec)
    print('SEMANTIC_PROCESSES', len(ranges), 'THREADS_EACH', threads, 'SAVED_PREFIX', saved, flush=True)

    worker_env = os.environ.copy()
    worker_env.pop('COMPUTE_POOL_RUN_DIR', None)
    jobs = []
    completed_paths = []
    try:
        for index, part in enumerate(ranges):
            part_cases = output / f'cases-{index:02d}.json'
            part_result = output / f'result-{index:02d}.json'
            if part_cases.exists():
                if read(part_cases) != part:
                    raise ValueError('Frozen semantic worker manifest differs')
            else:
                save_json(part_cases, part)
            completed_paths.append((part_result, part_cases, spec['ranges'][index]))
            if part_result.exists():
                continue
            cmd = ['bash', 'code/run.sh', 'phase3/semantic_check', str(part_cases), str(render),
                   str(part_result), '--threads', str(threads)]
            with (output / f'worker-{index:02d}.log').open('a') as log:
                child = subprocess.Popen(cmd, cwd=TASK, env=worker_env, stdout=log, stderr=log)
            jobs.append((child, part_result))
        while True:
            failed = [str(part) for child, part in jobs if child.poll() not in (None, 0)]
            if failed:
                raise RuntimeError('Semantic subprocess failed: ' + ', '.join(failed))
            done = saved
            for part_result, _, part_ids in completed_paths:
                part_cache = part_result.with_suffix('.parts.jsonl')
                if part_result.exists():
                    done += len(part_ids)
                elif part_cache.exists():
                    with part_cache.open() as current:
                        done += sum(1 for _ in current)
            shard_qa_resume.progress(done, len(rows), 'semantic')
            if all(child.poll() is not None for child, _ in jobs):
                break
            time.sleep(10)
    except BaseException:
        for child, _ in jobs:
            if child.poll() is None:
                child.terminate()
        for child, _ in jobs:
            child.wait()
        raise

    by_id = {item['sample_id']: item for item in prefix}
    for part_result, part_cases, part_ids in completed_paths:
        finished = read(part_result)
        if finished['selection_sha256'] != digest(part_cases) or finished['model'] != context['model'] or finished['render'] != context['render']:
            raise ValueError('Semantic subprocess used different inputs')
        if [item['sample_id'] for item in finished['items']] != part_ids:
            raise ValueError('Semantic subprocess did not cover its assigned samples')
        for item in finished['items']:
            if item['sample_id'] in by_id:
                raise ValueError('Duplicate semantic result')
            by_id[item['sample_id']] = item
    results = [by_id[key] for key in ids]
    if len(by_id) != len(ids):
        raise ValueError('Unexpected semantic results')
    counts = Counter(item['status'] for item in results)
    save_json(receipt, dict(context, scope='patch retrieval triage only, not a visual pass',
                            counts=counts, items=results))
    save_json(prefix_path.with_suffix('.config.json'), expected)
    emit(prefix_path, results)
    print('TRIAGE_COMPLETE', counts, flush=True)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--semantic-processes', type=int, required=True)
    parser.add_argument('--semantic-threads', type=int, required=True)
    options, remaining = parser.parse_known_args()
    if min(options.semantic_processes, options.semantic_threads) < 1:
        raise ValueError('Semantic CPU parameters must be positive')
    if options.semantic_processes * options.semantic_threads > len(os.sched_getaffinity(0)):
        raise ValueError('Semantic parallelism exceeds allocated CPU affinity')
    run = shard_qa_resume.run

    def run_stage(*args):
        if args[0] == 'phase3/semantic_check':
            return semantic(*args[1:4], options.semantic_threads, options.semantic_processes)
        if args[0] == 'build_training':
            raise ValueError('Parallel semantic continuation requires a completed assembly')
        return run(*args)

    shard_qa_resume.run = run_stage
    sys.argv[1:] = remaining
    shard_qa_resume.main()


if __name__ == '__main__':
    main()
