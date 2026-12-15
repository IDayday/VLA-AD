"""Decompose the fixed six-proposer interpolation on identical scene predictions."""
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import numpy as np

T=Path(__file__).resolve().parents[2]
BASE=T/'runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST'
HARD=T/'runtime/edge-target-explore/six-hard-closure/NAVTEST'
OUT=T/'results/evening-scorecard/closed-deployment/six-interpolation-components.json'

def rows(directory, name):
    with (directory/'complete.json').open() as f:
        doc=json.load(f)
    record=doc['models'][name]
    src=directory/name/'per-scene.csv.gz'
    with src.open('rb') as f:
        assert file_digest(f,'sha256').hexdigest()==record['files_sha256']['per-scene.csv.gz']
    with gzip.open(src,'rt') as f:
        body={r['token']:r for r in csv.DictReader(f)}
    assert len(body)==12146
    return body,record['value'],doc['predictions'][name]['sha256']

def number(value):
    try:
        return float(value)
    except (TypeError,ValueError):
        return np.nan

def main():
    counts={}
    linked={}
    roster,_,_=rows(BASE/'native-v2','proposal-ensemble-se2-mean')
    for v in ('v1','v2'):
        a,ascore,ash=rows(BASE/f'native-{v}','proposal-ensemble-se2-mean')
        h,hscore,hsh=rows(HARD/v,'six-hard-mean')
        tokens=sorted(a)
        assert set(tokens)==set(h)
        assert set(tokens)==set(roster)
        if v=='v2':
            assert all(a[t]['log_name']==h[t]['log_name']==roster[t]['log_name'] for t in tokens)
        labels=[roster[t]['log_name'].rsplit('_',2)[0] for t in tokens]
        groups,ind=np.unique(labels,return_inverse=True)
        assert len(groups)==44
        boot=np.random.default_rng(271674).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
        cols=sorted(set(a[tokens[0]])&set(h[tokens[0]])-{'token','log_name','start_time'})
        entries={}
        for k in cols:
            x=np.array([number(a[t][k]) for t in tokens]);y=np.array([number(h[t][k]) for t in tokens])
            valid=np.isfinite(x)&np.isfinite(y)
            assert np.array_equal(np.isfinite(x),np.isfinite(y))
            if not valid.any():
                continue
            d=100*(x[valid]-y[valid]);g=ind[valid]
            nums=np.bincount(g,minlength=len(groups))
            draw=(boot@np.bincount(g,weights=d,minlength=len(groups)))/(boot@nums)
            ci=np.quantile(draw,[.025,.975])
            entries[k]={'n':int(valid.sum()),'interpolated':float(100*x[valid].mean()),'hard':float(100*y[valid].mean()),
                        'delta_points':float(d.mean()),'ci95':ci.tolist(),'strictly_improved':int((d>1e-7).sum()),
                        'strictly_worsened':int((d< -1e-7).sum())}
        assert np.isclose(entries['score']['delta_points'],ascore-hscore,rtol=0,atol=1e-8)
        counts[v]=entries
        linked[v]={'interpolated':ash,'hard':hsh}
    assert linked['v1']==linked['v2']
    OUT.write_text(json.dumps({'estimand':'B one-third minus same six chosen slots averaged with zero interpolation',
                               'scenes':12146,'recordings':44,'bootstrap':10000,'seed':271674,'actions':linked,
                               'caution':'Component differences use their observed valid cases; nonlinear aggregate scores are measured directly.',
                               'protocols':counts},indent=2)+'\n')
    for v,x in counts.items():
        print(v,{k:(round(r['delta_points'],4),[round(y,4) for y in r['ci95']]) for k,r in x.items()})
if __name__=='__main__':
    main()

