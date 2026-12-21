"""Public checks, with no access to raw records, torch or simulation."""
from pathlib import Path
import sys,math,json
root=Path(__file__).resolve().parent
def read(n):
    return json.loads((root/(n+'.json')).read_bytes())
def near(x,y=0,eps=2e-5):
    assert abs(x-y)<=eps,(x,y)
def val(d,k):
    x,l,h=d[k]
    assert all(math.isfinite(t) for t in (x,l,h)) and h>=l
    return x
def check_diagnostics():
    c,u=read('components'),read('union')
    assert c['frames']==u['frames']==256 and c['keys']==u['keys']==[91,137]
    assert u['logs']==13 and c['checked_live']=={'1':True,'16':True}
    assert c['labels_sha256']==u['labels_sha256']
    assert len(u['live_sha256'])==10 and len(c['subsets'])==32
    m=c['metrics']
    near(val(m,'S'),88.80282766)
    near(val(m,'oracle_S'),96.56396529)
    gap=val(m,'regret')
    near(gap,val(m,'oracle_S')-val(m,'S'))
    assert val(u['mean_seed'],'union_S')<=90.26637
    for d in [*u['per_seed'].values(),u['mean_seed'],u['all9_plus_parent']]:
        near(val(d,'union_S'),val(d,'parent_S')+val(d,'recovered'))
        near(val(d,'recovered')+val(d,'uncovered'),gap)
        near(val(d,'overlap')+val(d,'recovered'),val(d,'sum_individual_gains'))
        near(val(d,'only_rescue_ceiling')+val(d,'except_rescue_ceiling'),val(m,'S')+val(m,'oracle_S'))
        near(sum(val(d,k) for k in d if k.startswith('distinct_') and k.endswith('_rate')),100)
    for k,t in u['mean_seed'].items():
        near(t[0],sum(val(d,k) for d in u['per_seed'].values())/3)
    for d in u['fixed_parent_groups'].values():
        near(sum(val(d,k) for k in ('severe','mid','rest')),val(d,'delta'))
    subs=c['subsets']
    for d in subs.values():
        near(val(d,'S'),val(m,'S')+val(d,'delta_S'))
        near(val(d,'delta_S'),val(d,'gain')-val(d,'harm'))
    names=list(c['shapley_S'])
    assert names==['NC','DAC','EP','TTC','Comfort']
    def score(mask):
        return val(subs['+'.join(n for j,n in enumerate(names) if mask&(1<<j)) or 'raw'],'S')
    near(score(31),val(m,'oracle_S'))
    for j,n in enumerate(names):
        bit=1<<j
        phi=sum((score(i|bit)-score(i))/(5*math.comb(4,bin(i).count('1'))) for i in range(32) if not i&bit)
        near(phi,val(c['shapley_S'],n))
    near(sum(x[0] for x in c['shapley_S'].values()),gap)
    for a,b in [('loss','regret'),('large_loss','large_loss'),('rescue_loss','rescue_below60')]:
        near(sum(val(m,'margin_'+k+'_'+a) for k in ('lt1','1to5','ge5')),val(m,b))
    if (root/'ep-split.json').exists():
        ep=read('ep-split')['unconditional_log_weighted_points']
        near(sum(val(d,'share') for d in ep.values()),100)
        near(sum(val(d,'delta') for d in ep.values()),val(subs['EP'],'delta_S'))
def main():
    assert __debug__
    check_diagnostics()
    runs=read('runs')
    pilot=read('inner-pilot')
    arms=['direct','utility','both','blind']
    exp=any(val(pilot['paired'][a+'_minus_base'],'S')>0 or
            val(pilot['levels'][a],'joint_oracle')-val(pilot['levels']['flat'],'joint_oracle')>=.5 for a in arms)
    assert exp==runs['continue_after_pilot']
    stages=['inner-pilot']+(['inner-full'] if exp else [])
    for stage in stages:
        d=read(stage)
        assert d['frames']==1646 and set(d['per_seed'])==({'19','37','71'} if stage=='inner-full' else {'19'})
        lv=d['levels']
        for arm,c in lv.items():
            near(val(c,'S')+sum(val(c,k+'_loss') for k in ('gate','ttc','progress','comfort')),100)
            near(val(c,'joint_oracle'),val(lv['Dense4096'],'S')+val(c,'gained'))
            delta=val(c,'S')-val(lv['Dense4096'],'S')
            near(delta,val(c,'gained')-val(c,'given_back'))
            near(delta,sum(val(c,k+'_delta') for k in ('rescue','mid','rest')))
            for k,v in c.items():
                near(v[0],sum(val(w[arm],k) for w in d['per_seed'].values())/len(d['per_seed']))
            if arm!='Dense4096':
                dif=d['paired'][arm+'_minus_base']
                ok=val(dif,'S')>0 and all(val(dif,k)>=t for k,t in [('F',-1),('W',-1),('WS',-.5)])
                assert d['inner_point_screen'][arm]==(arm if ok else 'Dense4096')
        for tag,entry in d['paired'].items():
            for k,v in entry.items():
                if tag=='interaction':
                    near(v[0],val(d['paired']['both_minus_direct'],k)-val(d['paired']['utility_minus_flat'],k))
                else:
                    a,b=tag.split('_minus_')
                    near(v[0],val(lv[a],k)-val(lv['Dense4096' if b=='base' else b],k))
        for seed,b in d['per_seed'].items():
            for arm in arms:
                tag=f'J{seed}_{arm}'
                r=read(tag+'/run')
                f=read(tag+'/fit')
                assert r==f['meta'] and r['teacher']==d['parent'] and r['arm']==arm and str(r['seed'])==seed
                assert r['batch']==64 and r['steps']==2048 and r['train']==16384 and r['valid']==1646
                assert f['complete'] and [h['step'] for h in f['history']]==[512,1024,1536,2048]
                best=max(f['history'],key=lambda h:h['val']['free_S'])
                assert best['step']==d['locked'][tag]['step']==f['best']['step']
                near(best['val']['free_S'],val(b[arm],'S'),1e-4)
                assert d['locked'][tag]['best']==runs['fits'][tag]['best']
                assert runs['fits'][tag]['timing']['seconds']>0
    print('PASS 10 winner archives, 32 substitutions, 5 Shapley values,',len(runs['fits']),'fits and inner screening')
if __name__=='__main__':main()
