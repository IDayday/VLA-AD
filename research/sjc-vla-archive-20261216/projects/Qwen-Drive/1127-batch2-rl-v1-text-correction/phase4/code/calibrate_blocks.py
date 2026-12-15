"""Benchmark three speculative cache/solver schedules against immutable official three-seed trajectories."""
from pathlib import Path
from collections import Counter
from statistics import median
import math,sys,time
from state import DATA,WORK3,read,write,case
from criteria import evaluate

CONFIG={'block1-batched':(1,True),'block2-single':(2,False),'block4-batched':(4,True)}
def prepare():
    for typ,(block,noise) in CONFIG.items():
        for f in (DATA/'screen/tree-smoke').glob('*/batch.json'):
            z=read(f);t=z['token'];dst=DATA/'screen/schedule-smoke'/typ/t
            if (dst/'batch.json').exists():continue
            write(dst/'batch.json',{**z,'token_block':block,'batched_noise':noise})
            (dst/'native-tree').touch()
            write(DATA/'screen-incoming'/f'calibrate-schedule-{typ}-{time.time_ns()}-{t}.json',str(dst))
def evaluate_all():
    report={}
    for typ,(block,bn) in CONFIG.items():
        rows=[];conf=Counter();times=[];ratios=[]
        for p in (DATA/'screen/schedule-smoke'/typ).glob('*/screen-scores.json'):
            d=p.parent;cfg=read(d/'batch.json');t=cfg['token'];scores=read(p)['results'];coords=read(d/'screen-actions.json')
            assert coords['token_block']==block and coords['batched_noise']==bn
            reference_time=read(DATA/'screen/tree-smoke'/t/'screen-actions.json')['wall_s']
            times.append(coords['wall_s']);ratios.append(coords['wall_s']/reference_time)
            for o in cfg['options']:
                if o['official']=='original':ref=evaluate(case(t)['scores'],case(t)['scores']);raw=read(WORK3/'evidence'/t/'ready.json')['trajectories']
                else:
                    f=Path(o['official']);ref=read(f/'decision.json');raw=read(f/'inference.json')['runs']
                c=scores[o['key']];conf[str((ref['accepted'],c['accepted']))]+=1
                xy=max(math.dist(x[:2],y[:2]) for k,track in coords['runs'][o['key']].items() for x,y in zip(track,raw[k]['submitted_trajectory']))
                rows.append({'scene':t,'option':o['key'],'reference':o['official'],'official':ref['accepted'],'screen':c['accepted'],'max_xy_m':xy,
                             'worst_pdms_gap':max(abs(c['scores'][k]['score']-ref['scores'][k]['score']) for k in c['scores'])})
        report[typ]=dict(n=len(rows),confusion=dict(conf),per_scene_runtime_s=times,runtime_ratio_vs_native_smoke=ratios,details=rows)
    write(DATA/'screen/block-calibration.json',report);print({k:(v['n'],v['confusion'],v['runtime_ratio_vs_native_smoke']) for k,v in report.items()})
if __name__=='__main__':prepare() if '--prepare' in sys.argv else evaluate_all()
