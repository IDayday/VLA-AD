"""Finite per-model scientific events; source data checked, no manual polling."""
from pathlib import Path
import datetime
import json
import math
import os
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'resources/STATIC_SCIENCE_WAITER_STATE_V1.json'


def read(path):
    for attempt in range(8):
        try:return json.loads(Path(path).read_text())
        except (OSError,json.JSONDecodeError):
            if attempt==7:raise
            time.sleep(min(3.,.2*2**attempt))


def save(state):
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2) + '\n')
    os.replace(temporary, STATE)


def main():
    state = read(STATE) if STATE.exists() else dict(early=[], accepted=[])
    while True:
        for index in range(12):
            slug = f'static{index:02d}'; config = ROOT / 'configs' / (slug + '.json')
            if not config.exists():
                continue
            cfg = read(config); name = cfg['name']
            run=ROOT/'workflow/runs'/name/'formal'
            lives=[run/f'epoch{epoch}/LIVE.json' for epoch in range(1,5)]
            lives=[path for path in lives if path.exists()]
            if name not in state['early'] and lives:
                first,d=read(lives[0]),read(lives[-1])
                elapsed=(datetime.datetime.fromisoformat(d['time'])-datetime.datetime.fromisoformat(first['time'])).total_seconds()+first.get('seconds',0)
                if elapsed>=300 or (run/'COMPLETE.json').exists():
                    assert cfg['seed'] == 20261027 and cfg['lambda_fixed'] == 1
                    assert cfg['teacher_count'] == 32768 and cfg['epochs'] == 4
                    assert d['calls'] == 3 and d['total'] == 1024 and d['step'] > 0
                    assert all(math.isfinite(d[k]) and d[k] >= 0 for k in ['loss', 'gradient', 'learning_rate'])
                    assert d['gradient'] > 0 and d['learning_rate'] > 0
                    receipt = dict(status='PASS_B16_S2_STATIC_EARLY_SCIENTIFIC_REVIEW',
                                   time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                   name=name, library=cfg['ablation_library'], progress=d,
                                   not_final_scientific_acceptance=True)
                    target = ROOT / 'resources' / (slug + '_EARLY_REVIEW_V1.json')
                    with target.open('x') as handle:
                        json.dump(receipt, handle, indent=2); handle.write('\n')
                    state['early'].append(name); save(state)
                    print(json.dumps(dict(event='S2_STATIC_EARLY_REVIEW', **receipt)), flush=True)
                    continue
            accepted = ROOT / 'accepted' / (name + '.json')
            if name not in state['accepted'] and accepted.exists():
                d = read(accepted)
                assert d['status'] == 'PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
                state['accepted'].append(name); save(state)
                print(json.dumps(dict(event='S2_STATIC_FULL_SCIENTIFIC_ACCEPTANCE',
                                      name=name, K=cfg['K'], library=cfg['ablation_library'],
                                      TEST=d['population_metrics']['TEST']['ePDMS'],
                                      delta_main=d['main_TEST_delta'], path=str(accepted))), flush=True)
                continue
        if len(state['accepted']) == 12:
            print('B16_STAGE2_ALL_TWELVE_STATIC_WORKFLOWS_REVIEWED', flush=True)
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
