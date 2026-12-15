from b19_common import *
def cases(branch):
    setup('failure_cohort/' + branch, 'v2')
    import numpy as np
    base = branch_root(branch)
    out = base / 'base'
    ctx = base / 'baseline_context'
    populations = read(base / 'base/BASELINE.json')['populations']
    meta = read(NV / 'resources/DATA.json')
    # Failure definition and all neighbor links come from this Base's actual full TRAIN S0.
    import pandas as pd
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    frame = pd.read_csv(populations['TRAIN']['CSVs'][0]['path'], float_precision='round_trip')
    assert set(frame['index']) == set(meta['indices']['TRAIN'])
    mapping = infer_start_adjacent_mapping(frame); following = {v: k for k, v in mapping.items()}
    failures = frame[frame['score'] < .7].sort_values('index')
    cases = []
    for row in failures.to_dict('records'):
        i = int(row['index']); case = dict(meta['rows'][i], population='TRAIN')
        # Original immutable metric cache; native raw records are read through this branch's context.
        case.update(cache=read(NV / f'results/TRAIN/case{i:06d}/COMPLETE.json')['cache'],
                    baseline_root=str(ctx / 'scores'), previous=mapping.get(case['token']),
                    following=following.get(case['token']), baseline_ePDMS_S0=float(row['score'] * 100))
        cases.append(case)
    rng = np.random.default_rng(20261113); rng.shuffle(cases)
    buckets = {}
    for c in cases: buckets.setdefault(c['session'], []).append(c)
    ordered = []
    while buckets:
        for session in list(buckets):
            ordered.append(buckets[session].pop())
            if not buckets[session]: del buckets[session]
    save(base / 'pairs/CASES.json', dict(status='READY_B19_OWN_TRAIN_S0_FAILURES', branch=branch,
         model=ref(out / 'COMPLETE.json'), baseline=ref(out / 'BASELINE.json'), scenes=len(ordered),
         cases=ordered, pilot_cases=ordered[:96], no_TEST_or_TUNE_fit=True,
         selection='Own updated Base TRAIN S0 official ePDMS<70; own fixed Base neighbors'))
    print('B19_BASE_AND_FAILURES_PREPARED', branch, len(ordered), flush=True)
