"""Measure the fast search approximation against archived official replay."""
from collections import Counter
from statistics import median
from pathlib import Path
import math
from state import DATA,WORK3,case,read,write
from criteria import evaluate
def main(stream='smoke'):
    values=[]; conf=Counter()
    for path in (DATA/'screen'/stream).glob('*/screen-scores.json'):
        token=path.parent.name;base=case(token)['scores']
        batch=read(path.parent/'batch.json'); screens=read(path)['results']; raw=read(path.parent/'screen-actions.json')
        for o in batch['options']:
            if o['official']=='original':
                plans=read(WORK3/'evidence'/token/'ready.json')['trajectories']
                ref=evaluate(base,base)
            else:
                par=Path(o['official'])
                plans=read(par/'inference.json')['runs'];ref=read(par/'decision.json')
            s=screens[o['key']];maxxy=max(math.dist(a[:2],b[:2]) for k,arr in raw['runs'][o['key']].items() for a,b in zip(arr,plans[k]['submitted_trajectory']))
            conf[str((ref['accepted'],s['accepted']))]+=1
            values.append({'token':token,'official':o['official'],'fast_accepted':s['accepted'],'official_accepted':ref['accepted'],
                           'max_xy_m':maxxy,'max_abs_seed_score_diff':max(abs(v['score']-ref['scores'][k]['score']) for k,v in s['scores'].items())})
    assert len({x['token'] for x in values})==4
    filename='calibration.json' if stream=='smoke' else 'native-tree-calibration.json'
    write(DATA/'screen'/filename,{'method':stream,'n':len(values),'confusion_official_then_approx':conf,'rows':values})
    print(len(values),dict(conf))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--stream',choices=['smoke','tree-smoke'],default='smoke')
    main(p.parse_args().stream)
