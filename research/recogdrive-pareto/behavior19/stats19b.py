"""Paired scene estimates. Bootstrap resamples entire driving logs."""
from collections import Counter,defaultdict
import csv,gzip,json,sys,math
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
def keyset(labels):return {x.replace('offset_touch','offset')for x in labels}
def values(s):
    a=keyset(s)
    switch='change_left'in a or 'change_right'in a
    ret='return_left'in a or 'return_right'in a
    return dict(keep='stay'in a,switch=switch,keep_switch=switch and 'stay'in a,three='stay'in a and 'change_left'in a and 'change_right'in a,
                excursion=ret,offset='offset'in a,two=len(a)>=2,three_modes=len(a)>=3,return_stay=ret and 'stay'in a)
def loadall(group):
    files=sorted((here/group).glob('*.json.gz'))
    a=[json.loads(gzip.decompress(f.read_bytes()))for f in files]
    assert len(a)==len({r['token']for r in a})
    return a
def stats(a,actors=None):
    counter=Counter();before=Counter();new=Counter();combined=Counter();fails=Counter()
    logs=defaultdict(list);labels=Counter();prior=Counter()
    for r in a:
        old=r['before'];ls=r['labels'];after=[l['mode']for l in ls]
        if ls:assert r['err']<1e-6
        orig=values(old);fresh=values(after);un=values(old+after)
        before.update(orig);new.update(fresh);combined.update(un)
        logs[r['log']].append([int(fresh[k])-int(orig[k]) for k in orig])
        counter.update(only_new_switch=int(fresh['switch']and not orig['switch']),lost_switch=int(orig['switch']and not fresh['switch']),
            no_gt_switch=any(l['mode'].startswith('change')and not l['gt_same']for l in ls),
            two_hclk=values([l['mode']for l in ls if l['raw'][6:8]==[1.,1.]])['two'],
            return_hclk=any(l['mode'].startswith('return')and l['raw'][6:8]==[1.,1.] for l in ls),
            switch_hclk=any(l['mode'].startswith('change')and l['raw'][6:8]==[1.,1.] for l in ls),
            shift_touch=any(l['mode']=='offset_touch' for l in ls),
            switch_no_qp=values([l['mode'] for l in ls if not l['src'].startswith('via')])['switch'],
            shift_no_qp=values([l['mode'] for l in ls if not l['src'].startswith('via')])['offset'],
            return_no_qp=values([l['mode'] for l in ls if not l['src'].startswith('via')])['excursion'])
        for l in ls:
            assert l['gap']>=.1 and len(l['plan'])==8 and all(l['raw'][i]==1 for i in (0,1,2,3,5))
            if l['grade']=='conditional':assert l['btype']==0 and l['wall']is not None
            labels[l['mode']]+=1
            prior[l['grade']]+=1
        fails.update(r.get('why',{}))
    totals=np.array([np.sum(v,axis=0) for v in logs.values()]);size=np.array([len(v)for v in logs.values()])
    idx=np.random.default_rng(190624).integers(len(logs),size=(5000,len(logs)))
    delta=totals[idx].sum(1)/size[idx].sum(1)[:,None]
    ci={k:list(np.round(np.quantile(100*d,[.025,.975]),2)) for k,d in zip(before.keys(),delta.T)}
    result=dict(n=len(a),logs=len(logs),cities=len({r['city']for r in a}),candidates=sum(r['n']for r in a),
      labels=sum(labels.values()),modes=labels,grades=prior,previous=before,standalone=new,union=combined,extra=counter,
      delta_pp_ci95=ci,worst_error=max(r.get('err',0.)for r in a),rejections=fails)
    if actors:
        ev=[x for x in actors if not x.get('skipped')]
        result['interaction']=dict(checked=len(ev),before=sum((Counter(r['before'])for r in ev),Counter()),combined=sum((Counter(r['combined'])for r in ev),Counter()))
    return result
def run():
    sets={};dev=set()
    for group in ('dev1','dev2','dev3','hold3'):
        a=loadall(group)
        if not a:continue
        ev=here/(group+'_actors.jsonl')
        actors=[json.loads(l)for l in open(ev)]if ev.is_file()else []
        if group.startswith('dev'):dev.update(r['log']for r in a)
        else:assert dev.isdisjoint(r['log']for r in a)
        sets[group]=stats(a,actors)
        print(group,len(a),sets[group]['standalone'],sets[group].get('interaction'),flush=True)
    out=here/'results.json'
    if len(sets)==4 and all(sets[k]['n']==72 for k in ['dev1','dev2','dev3'])and sets['hold3']['n']==275 and len(actors)==275:
        assert {r['row']for r in a}=={e['row']for e in actors}
        out.write_text(json.dumps(sets,ensure_ascii=False,indent=2))
    else:(here/'partial.json').write_text(json.dumps(sets,indent=2))
if __name__=='__main__':run()
