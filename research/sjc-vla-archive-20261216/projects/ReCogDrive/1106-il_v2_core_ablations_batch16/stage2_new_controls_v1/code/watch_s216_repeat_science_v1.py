"""Five-minute content reviews for the two TUNE-triggered S216 repeats."""
from s215_common_v1 import *
import math

EXTRA = ROOT / 'S216_targeted_build'


def main():
    assert read(EXTRA / 'REPEAT_DECISION_V1.json')['status'] == 'OPEN_S216_TWO_DECLARED_TRAINING_REPEATS'
    checks = []
    while True:
        for seed in [20261026, 20261028]:
            cp = EXTRA / f'optional_repeats/configs/S{seed}.json'
            cfg = read(cp)
            assert cfg['seed'] == seed and cfg['real_only_A3_and_F_training']
            assert cfg['teacher_count'] == 32768 and cfg['epochs'] == 4
            for kind in ['runs', 'scorers']:
                target = EXTRA / f'REPEATS/S{seed}/{kind}_EARLY_V1.json'
                if target.exists():
                    if str(target) not in checks: checks.append(str(target))
                    continue
                run = Path(cfg['workflow_root']) / kind / cfg['name'] / 'formal'
                done = (run / 'COMPLETE.json').exists()
                if kind == 'runs':
                    lives = [run / f'epoch{e}/LIVE.json' for e in range(1, 5)]
                    lives = [p for p in lives if p.exists()]
                    if not lives: continue
                    first, row = read(lives[0]), read(lives[-1])
                    elapsed = (datetime.datetime.fromisoformat(row['time']) -
                               datetime.datetime.fromisoformat(first['time'])).total_seconds() + first['seconds']
                    assert row['calls'] == 3
                else:
                    if not (run / 'LIVE.json').exists(): continue
                    row = read(run / 'LIVE.json')
                    init = read(run / 'INITIALIZATION.json')
                    elapsed = (datetime.datetime.fromisoformat(row['time']) -
                               datetime.datetime.fromisoformat(init['time'])).total_seconds()
                    assert init['no_historical_learned_init']
                    assert init['updated'] == ['attention', 'heads'] and init['views'] == 'current front only'
                if elapsed < 300 and not done: continue
                assert all(math.isfinite(float(row[k])) for k in ['loss', 'gradient'])
                assert row['loss'] >= 0 and row['gradient'] > 0
                save(target, dict(status='PASS_S216_REPEAT_TRAINING_SCIENTIFIC_CONTENT',
                     time=datetime.datetime.now(datetime.timezone.utc).isoformat(), seed=seed,
                     kind=kind, config=ref(cp), live=row, observed_training_seconds=elapsed,
                     classification='completed_short_training' if done and elapsed < 300 else
                                    'in_flight_five_minute' if elapsed <= 600 else 'late_content_review',
                     no_historical_A_or_F=True, real_only_A3_F=True,
                     full_independent_acceptance_still_required=True))
                checks.append(str(target))
                print(json.dumps(dict(event='S216_REPEAT_TRAINING_CONTENT_REVIEW', seed=seed,
                                      kind=kind, seconds=elapsed, evidence=str(target))), flush=True)
        if all((EXTRA / f'REPEATS/S{seed}/ACCEPTANCE_V1.json').exists() for seed in [20261026, 20261028]):
            assert len(checks) == 4
            save(EXTRA / 'REPEATS/SCIENTIFIC_REVIEWS_COMPLETE_V1.json', dict(
                status='PASS_BOTH_S216_REPEAT_A_AND_F_CONTENT_REVIEWS', evidence=[ref(p) for p in checks],
                not_a_replacement_for_full_ordinary_acceptance=True))
            print('S216_REPEAT_ALL_CONTENT_REVIEWS_AND_ACCEPTANCES_READY', flush=True)
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
