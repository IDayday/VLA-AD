"""Event-based scientific reviews of new training and accepted policies."""
from pathlib import Path
import datetime
import json
import math
import os
import time

ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/'resources/STAGE2_SCIENTIFIC_WAITER_STATE_V1.json'

def read(path):
    for attempt in range(8):
        try:return json.loads(Path(path).read_text())
        except (OSError,json.JSONDecodeError):
            if attempt==7:raise
            time.sleep(min(3.,.2*2**attempt))

def timestamp(value):return datetime.datetime.fromisoformat(value).timestamp()

def store(state):
    tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');os.replace(tmp,STATE)

def main():
    state=read(STATE) if STATE.exists() else dict(training=[],accepted=[])
    while not (ROOT/'resources/COMPREHENSIVE_DELIVERY_ACCEPTANCE_V1.json').exists():
        for cp in sorted((ROOT/'configs').glob('*.json')):
            cfg=read(cp)
            if not all(key in cfg for key in ['name','workflow_root','seed','K']):continue
            name=cfg['name'];root=Path(cfg['workflow_root'])
            for kind in ['runs','scorers']:
                label=name+'|'+kind
                if label in state['training']:continue
                run=root/kind/name/'formal'
                done=run/'COMPLETE.json';init=run/'INITIALIZATION.json'
                if kind=='runs':
                    lives=[run/f'epoch{epoch}/LIVE.json' for epoch in range(1,5)]
                    lives=[path for path in lives if path.exists()]
                    if not lives:continue
                    first,row=read(lives[0]),read(lives[-1])
                    elapsed=timestamp(row['time'])-timestamp(first['time'])+float(first.get('seconds',0.))
                else:
                    live=run/'LIVE.json'
                    if not live.exists():continue
                    row=read(live);elapsed=float(row.get('seconds',0.))
                    if init.exists():
                        initial=read(init)
                        if initial.get('time'):elapsed=max(elapsed,timestamp(row['time'])-timestamp(initial['time']))
                if not done.exists() and elapsed<300:continue
                assert cfg['seed'] in [20261026,20261027,20261028] and cfg['epochs']==4
                assert cfg['teacher_count']==32768 and cfg['view']=='current front only'
                assert cfg['no_CEM'] and cfg['no_synthetic']
                assert all(math.isfinite(float(row[key])) for key in ['loss','gradient'])
                assert row['gradient']>0 and row['loss']>=0
                if kind=='runs':
                    assert row['calls']==(0 if cfg.get('auxiliary_kind')=='TOKEN_READOUT' else 3)
                elif init.exists():
                    initial=read(init)
                    assert initial['no_historical_learned_init'] and initial['updated']==['attention','heads']
                    assert initial['views']=='current front only'
                classification='retrospective_short_or_already_completed_training' if done.exists() else 'in_flight_training_after_5_minutes'
                receipt=dict(status='PASS_B16_STAGE2_TRAINING_CONTENT_REVIEW',name=name,kind=kind,
                    classification=classification,progress=row,config=str(cp),
                    observed_training_elapsed_seconds=elapsed,monitor_version=2,
                    evidence_time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    not_final_scientific_acceptance=True)
                path=ROOT/'resources/scientific_phase_reviews'/(name+'_'+kind+'.json')
                path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():path.write_text(json.dumps(receipt,indent=2)+'\n')
                state['training'].append(label);store(state)
                print(json.dumps(dict(event='STAGE2_TRAINING_CONTENT_REVIEW',name=name,kind=kind,
                    classification=classification,progress=row,elapsed_training_seconds=elapsed)),flush=True)
        for path in sorted((ROOT/'accepted').glob('*.json')):
            if str(path) in state['accepted']:continue
            data=read(path);assert data['status'].startswith('PASS')
            state['accepted'].append(str(path));store(state)
            rows=data.get('population_metrics',{})
            print(json.dumps(dict(event='STAGE2_SCIENTIFIC_ACCEPTANCE_READY',path=str(path),
                status=data['status'],TEST=rows.get('TEST',{}).get('ePDMS'),
                delta_main=data.get('main_TEST_delta'),CI=data.get('TEST_session_paired_95pct'))),flush=True)
        time.sleep(30)
    print('STAGE2_COMPREHENSIVE_DELIVERY_ACCEPTED_WAITER_COMPLETE',flush=True)

if __name__=='__main__':main()
