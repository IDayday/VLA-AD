"""Audit raw receipts; run from task root. Does not change a run."""
import glob,json,csv,pickle,hashlib,sys
from pathlib import Path
import zipfile,numpy as np
import store
def read(p):return json.loads(Path(p).read_text())
def scores(a,b,eps=1e-9):
    if len(a)!=len(b):raise ValueError('coverage')
    diff=0.
    for x,y in zip(a,b):
        if x.keys()!=y.keys():raise ValueError('different keys')
        for k,v in x.items():
            if v==y[k]:continue
            if not isinstance(v,(int,float)) or not isinstance(y[k],(int,float)):raise ValueError((k,v,y[k]))
            diff=max(diff,abs(v-y[k]))
            if abs(v-y[k])>eps:raise ValueError((k,v,y[k]))
    return diff
def original(p):
    d=read(p);ev='native' in d
    folder=Path('runs/ref-eval' if ev else 'runs/reference')
    b=read(folder/'proof.json');n=len(d['plans']);obs=b['rows'][:n]
    assert d['driver']==b['info']
    assert d['hashes']==obs[0]['hashes']+[r['hashes'][-1] for r in obs[1:]],'JPEG mismatch'
    assert d['plans']==[r['track'] for r in obs],'track mismatch'
    assert d['poses'][:3+n]==b['proof']['poses'][:3+n],'ego mismatch'
    if ev:
        with next((folder/'openscene_format').glob('*.csv')).open() as f:assert d['native']==next(csv.DictReader(f))
    else:
        return scores(d['scores'],read(f"runs/official-v{d['version']}/v{d['version']}.json")['rows'][:n])
    return 0.
def audit(dest,ref=None):
    dest=Path(dest);spec=read(dest/'config.json')
    docs={};count=0
    for k in spec['tokens']:
        p=dest/k/'accepted.json'
        if not p.exists(): continue
        r=read(p);assert k==r['token'] and spec['tag']==r['tag']
        n=spec['steps']
        assert len(r['plans'])==n and len(r['hashes'])==3+n and len(r['poses'])==4+n
        assert np.isfinite(r['plans']).all() and np.isfinite(r['poses']).all()
        if spec['mode']=='mine':
            assert len(r['scores'])==n and r['selected']==[i for i,x in enumerate(r['scores']) if x['score']<spec['threshold']]
            a=p.parent/'samples.zip'
            if r['selected']:
                assert store.digest(a)==r['archive']['sha256']
                for item in store.load(a):
                    idx=item['id'][1]
                    for j,f in enumerate(item['history'],idx):
                        assert set(f['images'])==set(spec['save'])
                        for cam,b in f['images'].items():assert hashlib.sha256(b).hexdigest()==r['hashes'][j][cam]
                    count+=1
            else:assert not a.exists()
        else:assert float(r['native']['score'])>=0
        if r['driver']['model']=='ga2-ec' and k in ('099625c7410d5f29','330af4c06f715d2d'):original(p)
        if ref and k in ref:
            other=ref[k]
            for f in ('plans','poses','hashes','native','selected'):
                assert r.get(f)==other.get(f),(k,f)
            scores(r.get('scores',[]),other.get('scores',[]))
        docs[k]=r
    assert len(docs)==len(spec['tokens']),dest
    print('PASS',dest,len(docs),'episodes',count,'samples')
    return docs
if __name__=='__main__':
    if not sys.argv[1:]:
        for v in (1,2):
            print('lookahead',v,scores(read(f'checks/lookahead-v{v}.json'),read(f'runs/official-v{v}/v{v}.json')['rows'][:8]))
    baseline={}
    for arg in sys.argv[1:]:
        baseline.update(audit(arg,baseline))
