"""Identify distinct two-seed successes and retain the exact failed-noise geometry and best older alternative."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from state import DATA,WORK3,read,write,SEEDS
from summary import allowed_review_option
def analyze(args):
    t,row,live=args;dest=DATA/'two-seed-parents'/f'{t}.json';review=read(Path(row['prior_review']))
    options=[]
    for base in (DATA,WORK3):
        for f in (base/'jobs'/t).glob('*/decision.json'):
            if base==DATA:
                x=live['runs'].get(t+'/'+f.parent.name)
                if not x or not x['safe'] or x['accepted'] or x['mean']<.46:continue
            d=read(f);shape=d['style']
            if base==WORK3 and not allowed_review_option({'path':str(f.parent),'format':'v3','style':shape},review):continue
            if d['safe'] and not d['accepted']:options.append((f.parent,d))
    if not options:return
    two=[(p,d) for p,d in options if d['above70']>=2]
    if not two:return
    two.sort(key=lambda a:(-a[1]['mean'],abs(a[1]['style']['token_delta']),str(a[0])))
    qpath=DATA/'exact-boundaries'/f'{t}.json';gx=read(qpath) if qpath.exists() else {}
    known={a['path']:a for a in gx.get('closest',[])}
    if known:
        # Prefer a two-seed parent which still lies closer to the boundary than the initial text.
        same=[z for z in two if str(z[0]) in known]
        if same:
            picked=min(same,key=lambda z:(known[str(z[0])]['max_depth_m'],-z[1]['mean']))
            two=[picked]+[v for v in two if v[0]!=picked[0]]
    parent,d=two[0]
    failed=[s for s,z in d['scores'].items() if z['score']<.7]
    if len(failed)!=1:return
    fail=failed[0];alt=sorted((z for z in options if z[0]!=parent),key=lambda z:(-z[1]['scores'][fail]['score'],-z[1]['mean']))[:3]
    def describe(p,x):
        return dict(path=str(p),text=x['style']['corrected'],scores={s:r['score'] for s,r in x['scores'].items()},mean=x['mean'],
                    local_nearest_geometry=known.get(str(p)),failed_seed_components=x['scores'][fail])
    result={'token':t,'group':row['group'],'failed_seed':fail,'original':d['style']['original'],'strong_parent':describe(parent,d),
            'other_two_seed_parents':[describe(p,x) for p,x in two[1:5]],'alternatives_for_failed_seed':[describe(p,x) for p,x in alt],
            'image':str(WORK3/'evidence'/t/'overview.jpg'),'geometry_if_available':str(qpath) if qpath.exists() else None}
    write(dest,result);return t,row['group'],d['mean'],d['scores'][fail]['score']
def main():
    r=read(DATA/'roster.json');a=read(DATA/'accepted-pairs.json');l=read(DATA/'ledger-state.json')
    args=[(t,v,l) for t,v in r.items() if t not in a]
    with ThreadPoolExecutor(4) as pool:rows=[q for q in pool.map(analyze,args) if q]
    groups={g:[] for g in range(1,9)}
    for t,g,avg,last in sorted(rows,key=lambda x:-x[2]):groups[g].append(t)
    for g,ts in groups.items():write(DATA/'two-seed-priority'/f'{g}.json',ts)
    print('scenes',len(rows),{g:len(v) for g,v in groups.items()},flush=True)
if __name__=='__main__':main()
