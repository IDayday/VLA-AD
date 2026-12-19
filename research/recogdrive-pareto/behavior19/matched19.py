"""Compare unmodified coarse and direct banks under the same lane checks as the new proposals."""
from stats19b import *
def compare():
    ref={r['row']:r for r in loadall('prior3')};hold=loadall('hold3')
    assert len(ref)==len(hold)==275
    scores={k:Counter()for k in ['gt_sta','coarse','switch_time','lead','via','stored']}
    logs=defaultdict(list);quality=Counter()
    for r in hold:
        prev=ref[r['row']];assert prev['token']==r['token']
        z=prev['labels'];b=r['labels']
        filters={'gt_sta':[a['mode']for a in z if a['src']in ['81','82']],
          'coarse':[a['mode']for a in z],
          'switch_time':[a['mode']for a in b if a['src']in ('stay','offset','switch','excursion')],
          'lead':[a['mode']for a in b if not a['src'].startswith('via')],
          'via':[a['mode']for a in b],'stored':r['before']}
        for k,f in filters.items():scores[k].update(values(f))
        a1=values(filters['coarse']);a2=values(filters['via'])
        logs[r['log']].append([int(a2[k])-int(a1[k])for k in a1])
        for k in ['stay','change','offset','return']:
            sub=[a for a in b if a['mode'].startswith(k)]
            if not sub:continue
            for field,j in [('lk',6),('hc',7)]:
                quality[k+'_'+field+'_full_frames']+=int(any(a['raw'][j]==1 for a in sub))
        quality['oldcoarse_proposals']+=prev['n']
        quality['new_proposals']+=r['n']
        quality['oldcoarse_only_pair']+=a1['keep_switch'] and not a2['keep_switch']
        quality['new_only_pair']+=a2['keep_switch'] and not a1['keep_switch']
        quality['coarse_plus_new_pair']+=values(filters['coarse']+filters['via'])['keep_switch']
    idx=np.random.default_rng(190624).integers(len(logs),size=(5000,len(logs)))
    x=np.array([np.sum(v,axis=0)for v in logs.values()]);size=np.array([len(v)for v in logs.values()])
    ci={k:list(np.quantile(d,[.025,.975]).round(2))for k,d in zip(a1,(x[idx].sum(1)/size[idx].sum(1)[:,None]*100).T)}
    return dict(metrics=scores,details=quality,paired_vs_coarse_pp_ci95=ci)
def gapcheck():
    a=loadall('gap3');main={d['row']:d for d in loadall('hold3')}
    assert len(a)==275 and set(main)=={x['row']for x in a}
    totals=Counter();source=Counter();target=Counter();c=Counter();m=Counter()
    for d in a:
        assert d['token']==main[d['row']]['token']
        totals.update(attempted=bool(d['n']),candidates=d['n'],passed=bool(d['labels']),retained=len(d['labels']))
        if d['labels']:
            assert d['err']<=1.e-6
            source.update(d['spatial_events']);target.update(d['combined_events'])
            for key,val in d['combined_events'].items():
                if val and not d['spatial_events'][key]:c[key]+=1
        m.update(values([z['mode']for z in d['labels']+main[d['row']]['labels']]))
    return dict(totals=totals,prior_on_passed=source,combined_on_passed=target,increment=c,combined_modes=m)
if __name__=='__main__':
    a=compare()
    (here/'matched.json').write_text(json.dumps(a,indent=2))
    print(a,flush=True)
    if len(list((here/'gap3').glob('*.json.gz')))==275:
        g=gapcheck()
        (here/'gap.json').write_text(json.dumps(g,indent=2))
        print(g,flush=True)
