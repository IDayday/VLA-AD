"""Run with python -IB verify.py. No private paths, simulator or weights needed."""
import json,math,sys
from pathlib import Path
here=Path(__file__).resolve().parent
def read(p):
    return json.loads((here/p).read_text())
def near(x,y=0):
    assert math.isfinite(x) and abs(x-y)<2e-5,(x,y)
def main():
    assert __debug__
    runs=read('runs.json')
    prior=read(sys.argv[1] if len(sys.argv)>1 else "../noisemap23-scorer-results/runs.json")
    for field in ('pool_sha256','labels_sha256'):
        assert runs[field]==prior[field]
    r=read('routing.json')
    assert r['weights']==prior['fits']['Dense4096']['weights'] and all(r['checked_live'].values())
    m=r['metrics']
    near(m['S'][0],88.80282765971769)
    near(m['global_loss'][0]+m['local_loss'][0],m['oracle_S'][0]-m['S'][0])
    for i in (1,2,3,4,8):
        v='v%d_'%i
        near(m[v+'prune_loss'][0]+m[v+'rerank_loss'][0],m['oracle_S'][0]-m[v+'S'][0])
    for n,k in [(8,1),(16384,65)]:
        v=read('verified-%d.json'%n)
        assert v['verified'] and v['train']==n and v['chunks']==k and v['key']==24061907
        assert v['generated']==16*n and v['simulator_trajectories']==16*n+k*19
    assert all(v[k]==x for k,x in read('plan.json').items())
    groups=['D','D37','D71']
    tags=['P_'+a for a in ('plain','flat','pair','intent','id','sham')]
    tags+=[g+'_'+a for g in groups for a in ('flat','pair','intent')]
    assert set(tags)==runs['fits'].keys()
    same={}
    for tag,rec in runs['fits'].items():
        fit=read(tag+'/fit.json')
        run=read(tag+'/run.json')
        actual=read(tag+'/actual-16.json')
        pool=read(tag+'/pool.json')
        parent='FullParts' if tag.startswith('P') else 'Dense4096'
        assert run['parent']==parent==pool['parent']==rec['parent']
        assert run['teacher']==prior['fits'][parent]['weights']['pool']==rec['teacher']
        assert run['seed']==int(tag.split('_')[0][1:] or '19') and run['arm']==tag.split('_')[1]
        assert run['train']==(26222 if parent=='FullParts' else 16384)
        sig=[run[k] for k in ('plans','outcomes','rows')]
        assert same.setdefault(parent,sig)==sig
        assert run==fit['meta'] and fit['complete'] and run['steps']==2048 and run['batch']==64
        assert [h['step'] for h in fit['history']]==[512,1024,1536,2048]
        best=max(fit['history'],key=lambda h:h['val']['free_S'])
        assert best['step']==fit['best']['step']
        near(best['val']['free_S'],fit['best']['S'])
        assert rec['timing']['peak_allocated']>0 and rec['timing']['seconds']>0
        assert rec['live']['matched_frozen_poses_and_labels']==actual['replayed']==512
        assert actual['generated']==8192 and actual['arm']==pool['primary']==tag
        for other,h in pool['locked'].items():
            assert runs['fits'][other]['weights']['best']==h
        for x in actual['live_minus_batched'].values():near(x)
        for field in ('S','F','W','WS','W90','P','TTC','NC','DAC'):
            near(actual['levels'][tag][field][0],pool['levels'][tag][field][0])
        for name in [tag,tag+'.leaders']:
            d=pool['levels'][name]
            near(d['S'][0]+d['regret'][0],m['oracle_S'][0])
            near(d['S'][0]-pool['levels'][parent]['S'][0],d['gained'][0]-d['given_back'][0])
            near(d['regret'][0],sum(d['net_'+k+'_loss'][0] for k in ('gate','progress','ttc','comfort')))
        for x in pool['switch'][tag+'.leaders_minus_'+parent]['within_change']:near(x)
        d=actual['differences']['D0']
        assert actual['guards']['D0']==all(d[k][1]>=b for k,b in [('F',-1),('W',-1),('WS',-.5)])
    seeds=read('seeds.json')
    for a in ('flat','pair','intent'):
        m=seeds['levels'][a]
        for k in ('S','W90','gained','given_back','lost90','new90'):
            near(m[k][0],sum(read(g+'_'+a+'/pool.json')['levels'][g+'_'+a][k][0] for g in groups)/3)
        near(m['S'][0]-m['gained'][0]+m['given_back'][0],seeds['levels']['Dense4096']['S'][0])
        near(m['W90'][0]-m['newW90'][0]+m['lostW90'][0],seeds['levels']['Dense4096']['W90'][0])
    for name,d in seeds['paired_mean'].items():
        a,b=name.split('_minus_')
        for field,s in d.items():
            near(s[0],seeds['levels'][a][field][0]-seeds['levels'][b][field][0])
            near(s[0],sum(p[name][field][0] for p in seeds['by_seed'].values())/3)
        for g in groups:
            tag=g+'_'+a
            ref=b if b in ('Dense4096','D0','A') else g+'_'+b
            actual=read(tag+'/actual-16.json')
            pair=seeds['by_seed'][g[1:] or '19'][name]
            for field in ('S','F','P','TTC'):
                for x,y in zip(actual['differences'][ref][field],pair[field]):near(x,y)
    print('PASS routing, collection, 15 fits, 15 live aggregates, three paired seeds')
if __name__=='__main__':main()
