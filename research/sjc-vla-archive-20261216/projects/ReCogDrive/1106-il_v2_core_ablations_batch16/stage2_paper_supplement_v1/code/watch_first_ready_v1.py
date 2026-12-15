"""Foreground event waiter for the first Stage2 tasks; no GPU polling."""
from pathlib import Path
import datetime
import json
import math
import os
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'resources/FIRST_READY_WAITER_STATE_V1.json'


def read(path):
    return json.loads(Path(path).read_text())


def save(state):
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2) + '\n')
    os.replace(temporary, STATE)


def main():
    state = read(STATE) if STATE.exists() else dict(files=[], early=False)
    files = [
        ('S206_CPU_GEOMETRY_COMPLETE', ROOT / 'analysis/S206_bootstrap/COMPLETE.json'),
        ('S201_ACTUAL_F_REAL16_ACCEPTED', ROOT / 'resources/S2_01_REAL16_GATE_V1.json'),
        ('S201_ACTUAL_F_FULL_SCIENTIFIC_ACCEPTANCE', ROOT / 'accepted/S2_01_ACTUAL_FIXED_V1.json'),
    ]
    while True:
        cfg = read(ROOT / 'configs/S2_01_ACTUAL_FIXED.json')
        folder = ROOT / 'workflow/scorers' / cfg['name'] / 'formal'
        initialization, live = folder / 'INITIALIZATION.json', folder / 'LIVE.json'
        if not state['early'] and initialization.exists() and live.exists():
            init = read(initialization)
            age = (datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(init['time'])).total_seconds()
            if age >= 300:
                progress = read(live)
                assert cfg['seed'] == 20261027 and cfg['K'] == 32 and cfg['auxiliary_not_used']
                assert init['views'] == 'current front only' and init['no_historical_learned_init']
                assert all(math.isfinite(progress[k]) for k in ['loss', 'gradient'])
                assert progress['gradient'] > 0
                state['early'] = True; save(state)
                receipt = dict(status='PASS_B16_S201_EARLY_F_SCIENTIFIC_REVIEW',
                               elapsed_from_initialization_seconds=age, progress=progress,
                               actual_G_inputs=True, full_final_acceptance_still_required=True)
                target = ROOT / 'resources/S201_EARLY_F_REVIEW_V1.json'
                with target.open('x') as handle:
                    json.dump(receipt, handle, indent=2); handle.write('\n')
                print(json.dumps(dict(event='S201_EARLY_F_REVIEW', **receipt)), flush=True)
                return
        for label, path in files:
            if label not in state['files'] and path.exists():
                data = read(path); state['files'].append(label); save(state)
                print(json.dumps(dict(event=label, path=str(path), status=data['status'],
                                      population_metrics=data.get('population_metrics'),
                                      rows=data.get('rows'))), flush=True)
                return
        if len(state['files']) == len(files):
            print('B16_STAGE2_FIRST_READY_ALL_EVENTS_REVIEWED', flush=True)
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
