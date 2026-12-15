"""Continuous task-owned early-content and full-acceptance event monitor."""
from pathlib import Path
import datetime, json, math, os, time

ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/'resources/DIMENSION123_SCIENCE_STATE_V1.json'

def read(path):
    for i in range(8):
        try:return json.loads(Path(path).read_text())
        except (OSError,json.JSONDecodeError):
            if i==7:raise
            time.sleep(min(3,.2*2**i))

def main():
    graph=ROOT/'resources/DIMENSION123_TASK_GRAPH_V1.json'
    while not graph.exists():time.sleep(15)
    state=read(STATE) if STATE.exists() else dict(early=[],accepted=[])
    models=read(graph)['models']
    while True:
        for m in models:
            cfg=read(m['config']['path']);name=cfg['name']
            assert cfg['seed']==20261027 and cfg['lambda_fixed']==1 and cfg['K']==32
            assert cfg['teacher_count']==32768 and cfg['epochs']==4
            if name not in state['early']:
                progress=[]
                for epoch in range(1,5):
                    p=Path(cfg['workflow_root'])/'runs'/name/f'formal/epoch{epoch}/LIVE.json'
                    if p.exists():progress.append(read(p))
                if progress and sum(d.get('seconds',0) for d in progress)>=300:
                    d=progress[-1]
                    assert d['calls']==3 and d['step']>0 and d['total']==1024
                    assert all(math.isfinite(d[k]) and d[k]>=0 for k in ['loss','gradient','learning_rate'])
                    assert d['gradient']>0 and d['learning_rate']>0
                    out=dict(status='PASS_D123_EARLY_SCIENTIFIC_CONTENT_REVIEW',
                        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),name=name,
                        dimension=m['dimension'],progress=d,not_final_research_acceptance=True)
                    p=ROOT/'resources/progress_reviews'/f'{name}_EARLY_V1.json'
                    with p.open('x') as f:json.dump(out,f,indent=2)
                    state['early'].append(name)
                    print(json.dumps(dict(event='D123_EARLY_REVIEW',**out)),flush=True)
            accepted=ROOT/'accepted'/(name+'.json')
            if name not in state['accepted'] and accepted.exists():
                d=read(accepted);assert d['status']=='PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
                state['accepted'].append(name)
                print(json.dumps(dict(event='D123_FULL_ACCEPTANCE',dimension=m['dimension'],
                    TEST=d['population_metrics']['TEST']['ePDMS'],delta_main=d['main_TEST_delta'],
                    source=str(accepted))),flush=True)
        tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');os.replace(tmp,STATE)
        if len(state['accepted'])==len(models):return
        time.sleep(60)

if __name__=='__main__':main()
