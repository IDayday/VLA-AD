"""Find independently validated texts whose safe seeds or local safety terms complement each other."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from state import DATA,WORK3,read,write,SEEDS,case
from summary import allowed_review_option

SAFETY=('no_at_fault_collisions','drivable_area_compliance')
COMPONENTS=(*SAFETY,'time_to_collision_within_bound','ego_progress','comfort')
def candidates(t,row,audit):
    review=read(Path(row['prior_review']))
    baseline=case(t)['scores']
    options=[]
    for phase in (WORK3,DATA):
        for f in (phase/'jobs'/t).glob('*/decision.json'):
            d=read(f)
            if d['accepted'] or not d['safe']:continue
            if phase==WORK3:
                if not allowed_review_option({'path':str(f.parent),'format':'v3','style':d['style']},review):continue
            elif audit.get(f'{t}/{f.parent.name}',{}).get('verdict')=='exclude':continue
            gains=frozenset((k,c) for k,m in d['scores'].items() for c in COMPONENTS if m[c]-baseline[k][c]>.08)
            high=frozenset(k for k,m in d['scores'].items() if m['score']>=.7)
            if not gains and not high:continue
            options.append((f,d,gains,high))
    best={}
    for a,b in combinations(options,2):
        _,x,u,h=a;_,y,v,j=b
        different_seeds=bool(h-j and j-h)
        if not different_seeds and not (u-v and v-u):continue
        combined=[max(x['scores'][s]['score'],y['scores'][s]['score']) for s in map(str,SEEDS)]
        upper=sum(combined)/3
        if len(h|j)<2 or upper<.7:continue
        signature=(h,j,u-v,v-u)
        quality=(int(different_seeds),len(h|j),upper,max(x['mean'],y['mean']),min(x['mean'],y['mean']))
        def brief(option):
            p,z,g,hi=option
            return {'path':str(p.parent),'text':z['style']['corrected'],'scores':{k:z['scores'][k]['score'] for k in sorted(z['scores'])},
                    'cleared_seeds':sorted(hi),'improved_components':[list(v) for v in sorted(g)]}
        if signature not in best or quality>best[signature][0]:
            best[signature]=(quality,[brief(a),brief(b)])
    if best:
        chosen=sorted(best.values(),key=lambda x:x[0],reverse=True)[:3]
        write(DATA/'complementary'/f'{t}.json',{'token':t,'group':row['group'],'visual':str(WORK3/'evidence'/t/'overview.jpg'),
              'pairs':[{'distinct_passing_seeds':bool(q[0]),'either_seed_mean_upper_bound':q[2],'parents':pair} for q,pair in chosen]})
        return row['group'],t,chosen[0][0]
def main():
    r=read(DATA/'roster.json');accepted=read(DATA/'accepted-pairs.json');ledger=read(DATA/'ledger-state.json')
    remaining=[t for t in r if t not in accepted]
    with ThreadPoolExecutor(4) as pool:
        out=[p for p in pool.map(lambda t:candidates(t,r[t],ledger['audit']),remaining) if p]
    for i in range(1,9):
        rows=sorted([(t,q) for g,t,q in out if g==i],key=lambda x:x[1],reverse=True)
        write(DATA/'complementary-priority'/f'{i}.json',[t for t,_ in rows])
    print('eligible pairs of parents in distinct scenes',len(out),flush=True)
if __name__=='__main__':main()
