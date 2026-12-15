"""Check small-K training after five minutes across epochs, with honest retrospective review."""
from pathlib import Path
import datetime
import json
import math
import os
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'resources/SMALL_K_PHASE_WAITER_STATE_V1.json'


def read(path):
    return json.loads(Path(path).read_text())


def main():
    seen = read(STATE)['reviewed'] if STATE.exists() else []
    while True:
        for slug in ['n13', 'n14', 'n15']:
            if slug in seen:
                continue
            cfg = read(ROOT / 'configs/NEW' / (slug + '.json'))
            assert cfg['K'] in [1, 4, 8] and cfg['seed'] == 20261027
            assert cfg['lambda_fixed'] == 1 and cfg['teacher_count'] == 32768
            assert cfg['course'] == 'DIRECT3' and cfg['epochs'] == 4
            run = Path(cfg['workflow_root']) / 'runs' / cfg['name'] / 'formal'
            live = [read(run / f'epoch{epoch}/LIVE.json') for epoch in range(1, 5)
                    if (run / f'epoch{epoch}/LIVE.json').exists()]
            complete = (run / 'COMPLETE.json').exists()
            elapsed_training = sum(item['seconds'] for item in live)
            if not complete and elapsed_training < 300:
                continue
            assert live
            last = live[-1]
            assert last['calls'] == 3 and last['total'] == 1024 and last['step'] > 0
            for item in live:
                assert item['calls'] == 3 and item['total'] == 1024
                assert all(math.isfinite(item[k]) and item[k] >= 0
                           for k in ['loss', 'gradient', 'learning_rate'])
                assert item['gradient'] > 0 and item['learning_rate'] > 0
            finished = []
            for epoch in range(1, 5):
                path = run / f'epoch{epoch}/COMPLETE.json'
                if not path.exists():
                    continue
                row = read(path)
                assert row['calls'] == 3 and row['exposed'] == 32768
                assert not row['engineering_only']
                ranks = [read(run / f'epoch{epoch}/rank{rank:02d}_FINAL.json') for rank in range(16)]
                assert len({x['weights_sha256'] for x in ranks}) == 1
                assert len({x['frozen_hash'] for x in ranks}) == 1
                assert all(x['exposed'] == 32768 for x in ranks)
                assert all(math.isfinite(x['loss']) and math.isfinite(x['gradient'])
                           and x['gradient'] > 0 for x in row['trace'])
                finished.append(epoch)
            if complete:
                assert finished == [1, 2, 3, 4]
            result = dict(
                status='PASS_COMPLETED_SMALL_K_COURSE_RETROSPECTIVE' if complete
                else 'PASS_SMALL_K_WHOLE_COURSE_FIVE_MINUTE_CHECK',
                time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                slug=slug, name=cfg['name'], K=cfg['K'], complete=complete,
                last_live=last, summed_epoch_training_seconds=elapsed_training,
                finished_epochs=finished,
                retrospective_not_claimed_as_live_early_review=complete,
                prior_waiter_limitation='First epoch alone can be under 300 seconds while total training is longer.',
                final_full_ordinary_acceptance_separate=True,
            )
            out = ROOT / 'resources/progress_reviews' / (cfg['name'] + '_WHOLE_COURSE_PHASE_V1.json')
            with out.open('x') as handle:
                json.dump(result, handle, indent=2)
                handle.write('\n')
            seen.append(slug)
            temp = STATE.with_suffix('.tmp')
            temp.write_text(json.dumps(dict(reviewed=seen), indent=2) + '\n')
            os.replace(temp, STATE)
            print(json.dumps(dict(event='SMALL_K_COURSE_PROTOCOL_REVIEW', **result)), flush=True)
            return
        if len(seen) == 3:
            print('ALL_SMALL_K_WHOLE_COURSE_PHASE_REVIEWS_COMPLETE', flush=True)
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
