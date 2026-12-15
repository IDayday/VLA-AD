"""Foreground scientific stage and report-event waiter for appended D16/D12/D8."""
from pathlib import Path
import datetime
import hashlib
import json
import math
import os
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'resources/LOW_DIMENSION_WAITER_STATE_V1.json'


def read(path):
    return json.loads(Path(path).read_text())


def save(state):
    temp = STATE.with_suffix('.tmp')
    temp.write_text(json.dumps(state, indent=2) + '\n')
    os.replace(temp, STATE)


def main():
    state = read(STATE) if STATE.exists() else dict(early=[], accepted=[], files=[])
    graph = read(ROOT / 'resources/LOW_DIMENSION_TASK_GRAPH_V1.json')
    while True:
        for model in graph['models']:
            cfg = read(model['config']['path'])
            name = cfg['name']
            live = Path(cfg['workflow_root']) / 'runs' / name / 'formal/epoch1/LIVE.json'
            if name not in state['early'] and live.exists():
                d = read(live)
                if d.get('seconds', 0) >= 300:
                    assert cfg['seed'] == 20261027 and cfg['lambda_fixed'] == 1
                    assert cfg['teacher_count'] == 32768 and cfg['epochs'] == 4
                    assert d['calls'] == 3 and d['total'] == 1024 and d['step'] > 0
                    assert all(math.isfinite(d[k]) and d[k] >= 0 for k in ['loss', 'gradient', 'learning_rate'])
                    assert d['gradient'] > 0 and d['learning_rate'] > 0
                    proof = dict(status='PASS_ADDED_LOW_DIMENSION_EARLY_SCIENTIFIC_REVIEW',
                                 time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                 name=name, dimension=model['dimension'], progress=d,
                                 not_final_research_acceptance=True)
                    target = ROOT / 'resources/progress_reviews' / (name + '_EARLY.json')
                    with target.open('x') as handle:
                        json.dump(proof, handle, indent=2)
                    state['early'].append(name)
                    save(state)
                    print(json.dumps(dict(event='LOW_DIMENSION_EARLY_REVIEW', **proof)), flush=True)
                    return
            accepted = ROOT / 'accepted' / (name + '.json')
            if name not in state['accepted'] and accepted.exists():
                d = read(accepted)
                assert d['status'] == 'PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
                state['accepted'].append(name)
                save(state)
                print(json.dumps(dict(event='LOW_DIMENSION_FULL_SCIENTIFIC_ACCEPTANCE', name=name,
                                      dimension=model['dimension'],
                                      TEST=d['population_metrics']['TEST']['ePDMS'],
                                      delta_main=d['main_TEST_delta'], source=str(accepted))), flush=True)
                return
        for label, path in [
            ('LOW_DIMENSION_SCIENTIFIC_FIGURES_READY', ROOT / 'figures_lowdim_v2/COMPLETE.json'),
            ('LOW_DIMENSION_FORMAL_REPORTS_READY', ROOT / 'resources/REPORTS_COMPLETE_V4.json'),
            ('LOW_DIMENSION_FINAL_REPORTS_ACCEPTED', ROOT / 'resources/FINAL_REPORT_ACCEPTANCE_V4.json'),
        ]:
            if label not in state['files'] and path.exists():
                state['files'].append(label)
                save(state)
                print(json.dumps(dict(event=label, path=str(path),
                                      sha256=hashlib.sha256(path.read_bytes()).hexdigest())), flush=True)
                return
        time.sleep(30)


if __name__ == '__main__':
    main()
