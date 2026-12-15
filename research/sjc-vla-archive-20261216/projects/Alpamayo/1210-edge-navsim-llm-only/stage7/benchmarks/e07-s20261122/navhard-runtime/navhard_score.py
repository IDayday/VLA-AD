"""Stream the 32-core official reactive-IDM scorer and NAVHARD two-stage aggregation."""
import argparse
import faulthandler
import os
import json
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import pandas as pd

from source_data import BATCH4
TASK = BATCH4
ROOT = TASK / "selection/early_test"
sys.path.insert(0, str(TASK / 'selection/code'))
import score_stream


def traced_score_case(*args):
    case = args[1]
    target = TRACE / (str(os.getpid()) + ".json")
    record = dict(pid=os.getpid(), token=case["token"], state="START", time=time.time())
    target.write_text(json.dumps(record))
    result = ORIGINAL_SCORER(*args)
    record.update(state="PASS", time=time.time())
    target.write_text(json.dumps(record))
    return result


def setup(out):
    faulthandler.enable()
    global ORIGINAL_SCORER, TRACE
    TRACE = out.parent / "score-diagnostics-v2"
    TRACE.mkdir(exist_ok=True)
    score_stream.init(2, out)
    from score import scoring
    score_stream.SETTINGS = scoring(2, navhard=True)
    ORIGINAL_SCORER = score_stream.SCORER
    score_stream.SCORER = traced_score_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('--workers', default=32, type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = args.out
    case_file = out / 'cases.json' if args.smoke else ROOT / 'index/navhard-cases.json'
    cases = json.loads(case_file.read_bytes())
    blocks = [cases[n:n+32] for n in range(0, len(cases), 32)]
    scored = out / 'v2'
    scored.mkdir(exist_ok=True, parents=True)
    pending = set(range(len(blocks)))
    running = set()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=(scored,)) as executor:
        while pending or running:
            for i in sorted(pending):
                target = scored / f'{i:05}.pkl'
                pred = out / 'pred' / f'{i:05}.npz'
                if target.exists():
                    pending.remove(i)
                elif pred.exists() and len(running) < args.workers * 2:
                    running.add(executor.submit(score_stream.block, 2, blocks[i], pred, target, args.seed))
                    pending.remove(i)
            if running:
                ready, running = wait(running, timeout=1, return_when=FIRST_COMPLETED)
                for item in ready:
                    try:
                        item.result()
                    except BaseException:
                        print("SCORER_PROCESS_EXIT_CODES", {pid: proc.exitcode for pid, proc in (executor._processes or {}).items()}, flush=True)
                        raise
            elif pending:
                time.sleep(1)
    setup(scored)
    raw = pd.concat([pd.read_pickle(scored / f'{i:05}.pkl') for i in range(len(blocks))], ignore_index=True)
    if sorted(raw.token) != sorted(c['token'] for c in cases) or not raw.seed.eq(args.seed).all():
        raise ValueError('Unexpected NAVHARD scoring coverage or seeds')
    from aggregate import reduce_seed
    pair_file = out / 'pairs.json' if args.smoke else ROOT / 'index/navhard-pairs.json'
    pairs = json.loads(pair_file.read_bytes())
    mapping = {(start, end): [tuple(pair) for pair in synthetic] for start, end, synthetic in pairs}
    frame, summary = reduce_seed(raw, 2, mapping)
    if not all(0 <= summary[k] <= 100 for k in ('value', 'stage1', 'stage2')):
        raise ValueError(f'NAVHARD aggregate out of bounds: {summary}')
    frame.drop(columns=['ego_simulated_states'], errors='ignore').to_pickle(scored / 'official-pair-scores.pkl')
    summary.update(coverage=len(cases), seed=args.seed, split='NAVHARD', pairs=len(mapping))
    target = scored / 'accepted.json'
    target.with_suffix('.tmp').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    target.with_suffix('.tmp').replace(target)
    print(summary)


if __name__ == '__main__':
    main()
