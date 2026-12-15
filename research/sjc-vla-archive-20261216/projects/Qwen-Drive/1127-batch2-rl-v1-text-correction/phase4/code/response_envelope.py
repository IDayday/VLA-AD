"""Quantify which noise realizations improve under previously tested language, without mixing them for acceptance."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict,Counter
from pathlib import Path
from state import DATA,WORK3,SEEDS,read,write,case
from summary import allowed_review_option

def scene(args):
    t,row,history,ruled=args; c=case(t);b=c['scores'];review=read(Path(row['prior_review']));pool=[]
    for z in history:
        if allowed_review_option(z,review):pool.append((z['path'],z['style']['corrected'],z['scores']))
    for root in (WORK3,DATA):
        for f in (root/'jobs'/t).glob('*/decision.json'):
            d=read(f);sty=d['style'];path=str(f.parent)
            if root==WORK3 and not allowed_review_option({'path':path,'format':'v3','style':sty},review):continue
            if root==DATA and ruled.get(t+'/'+f.parent.name,{}).get('verdict')=='exclude':continue
            pool.append((path,sty['corrected'],d['scores']))
    best={}; original={k:s['score'] for k,s in b.items()};xhigh={}
    for k in b:
        candidates=[]
        for path,txt,scores in pool:
            m=scores[k]
            if all(m[c]>=b[k][c] for c in ('no_at_fault_collisions','drivable_area_compliance')):
                candidates.append({'score':m['score'],'path':path,'text':txt,'components':m})
        candidates.sort(key=lambda q:-q['score'])
        best[k]=candidates[:2];xhigh[k]=max([q['score'] for q in candidates]+[b[k]['score']])
    v=sum(xhigh.values())/3;count=sum(n>=.70 for n in xhigh.values())
    entry=dict(token=t,group=row['group'],tested_texts=len(pool),baseline=original,upper_by_seed=xhigh,upper_mean=v,
               n_seeds_ever_high=count,separate_texts_could_pass=bool(v>=.7 and count>=2),best_by_seed=best,
               note='按种子从多份文本中分别挑高分，仅是历史表达的诊断上界，不构成可验收配对。')
    write(DATA/'response-envelope'/f'{t}.json',entry)
    return {k:entry[k] for k in ('token','group','tested_texts','upper_mean','n_seeds_ever_high','separate_texts_could_pass')}
def main():
    roster=read(DATA/'roster.json');a=read(DATA/'accepted-pairs.json');st=read(DATA/'ledger-state.json');hist=read(WORK3/'history.json')
    args=[(t,r,hist.get(t,{}).get('options',[]),st['audit']) for t,r in roster.items() if t not in a]
    with ThreadPoolExecutor(4) as ex:rows=list(ex.map(scene,args))
    write(DATA/'response-envelope-index.json',{'snapshot_admitted':len(a),'rows':rows,
               'could_pass_only_with_relaxed_same_text_constraint':sum(r['separate_texts_could_pass'] for r in rows),
               'number_of_seeds_ever_at_70':Counter(r['n_seeds_ever_high'] for r in rows)})
    print('done',len(rows),sum(r['separate_texts_could_pass'] for r in rows),flush=True)
if __name__=='__main__':main()
