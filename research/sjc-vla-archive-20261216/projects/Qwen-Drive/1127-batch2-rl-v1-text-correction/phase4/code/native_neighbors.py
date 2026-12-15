"""Find already successful native RL rationales in nearby frames of the same TRAIN logs."""
from collections import defaultdict,Counter
from pathlib import Path
import csv,gzip,json,math,re
import numpy as np
from state import DATA,WORK3,read,write,SEEDS,MAIN_SEED,case
from common import BATCH,FORMAL

def main():
    roster=read(DATA/'roster.json')
    queries=read(BATCH/'resources/nav-queries.json')
    mapping=read(BATCH/'resources/nav-scoring.json')['TRAIN']
    metrics=defaultdict(dict)
    for s in SEEDS:
        with gzip.open(FORMAL/f'nav-score/v1-train/v1-TRAIN/summary/rl-{s}.csv.gz','rt') as f:
            for r in csv.DictReader(f):
                metrics[r['token']][str(s)]={k:float(r[k]) for k in ('score','no_at_fault_collisions','drivable_area_compliance')}
    success=defaultdict(list)
    for item in mapping:
        t=item['token'];q=queries[item['query']];ms=metrics[t]
        if len(ms)==3 and all(c['score']>=.7 and c['no_at_fault_collisions']==c['drivable_area_compliance']==1 for c in ms.values()):
            success[q['log_name']].append((q['frame_index'],t))
    target_options={};targets=set()
    for t in roster:
        q=case(t)['query'];lst=[(n-q['frame_index'],v) for n,v in success[q['log_name']] if 0<abs(n-q['frame_index'])<=45]
        lst=sorted(lst,key=lambda x:abs(x[0]))[:50];target_options[t]=lst;targets.update(v for _,v in lst)
    index=FORMAL/'accepted/v2/index'
    base=Path(read(index/'acceptance.json')['predictions_root'])
    shards=defaultdict(dict)
    with gzip.open(index/'samples.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line)
            if r['token'] in targets and r['model']=='rl' and int(r['seed'])==MAIN_SEED and 'TRAIN' in r['splits']:
                shards[(base/r['file']).resolve()][r['line']]=(r['token'],r['sample_id'])
    archive={};done=0
    for p,rows in shards.items():
        with gzip.open(p,'rt') as f:
            for i,line in enumerate(f):
                if i not in rows:continue
                t,sid=rows[i];r=json.loads(line);assert r['sample_id']==sid and r['seed']==MAIN_SEED
                x=np.array(r['submitted_trajectory']);rawnav=r['input']['navigation']
                archive[t]=dict(text=r['reasoning'],nav=rawnav,scores={k:v['score'] for k,v in metrics[t].items()},source={'file':str(p),'line':i,'sample_id':sid},
                                xy_at_1_2_3_4s=np.round(x[1::2,:2],2).tolist(),heading_at_1_2_3_4s_deg=np.round(np.degrees(x[1::2,2]),1).tolist())
        done+=1
        if done%25==0:print('shards',done,'of',len(shards),'donors',len(archive),flush=True)
    assert set(archive)==targets
    coverage=Counter()
    for t,lst in target_options.items():
        e=read(WORK3/'evidence'/t/'ready.json');nav=e['input']['navigation'];old=e['reasoning']
        opts=[];seen={old}
        for gap,token in lst:
            x=archive[token]
            if x['text'] in seen or x['nav']!=nav:continue
            seen.add(x['text']);opts.append(dict(token=token,frame_gap=gap,approximate_dt_s=round(.5*gap,1),**x))
        if opts:coverage['has_native_alternate']+=1
        if any(abs(o['frame_gap'])<=6 for o in opts):coverage['within_3s']+=1
        write(DATA/'native-neighbors'/f'{t}.json',dict(token=t,original=old,native_options=opts[:12]))
    write(DATA/'native-neighbor-index.json',dict(training_population=len(mapping),native_successful_donor_scenes=len(archive),target_cases=len(roster),
                                               accepted_source_shards=len(shards),coverage=coverage,criteria='all three original seed PDMS >=70 with NC=DAC=1'))
    print('complete',coverage,flush=True)
if __name__=='__main__':main()
