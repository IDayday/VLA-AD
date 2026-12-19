from stats19b import *
def check():
    prior={r['row']:r for r in loadall('prior3')}
    small=loadall('budget3')
    assert len(prior)==len(small)==275 and {a['row']for a in small}==set(prior)
    by=defaultdict(list);d=Counter()
    for r in small:
        orig=prior[r['row']]
        assert r['token']==orig['token'] and r['n']<=orig['n']
        new=values([l['mode']for l in r['labels']]);old=values([l['mode']for l in orig['labels']])
        by[r['log']].append([int(new[k])-int(old[k])for k in old])
        d.update(positive=int(not old['keep_switch']and new['keep_switch']),negative=int(old['keep_switch']and not new['keep_switch']))
    idx=np.random.default_rng(190624).integers(len(by),size=(5000,len(by)))
    x=np.array([np.sum(v,axis=0) for v in by.values()]);length=np.array([len(v)for v in by.values()])
    ci={k:list(np.round(np.quantile(dd,[.025,.975]),2))for k,dd in zip(old,(100*x[idx].sum(1)/length[idx].sum(1)[:,None]).T)}
    out=stats(small);out.update(paired_pp_ci95=ci,discordant=d)
    (here/'budget.json').write_text(json.dumps(out,indent=2))
    print(out['candidates'],out['standalone'],ci['keep_switch'],d)
if __name__=='__main__':check()
