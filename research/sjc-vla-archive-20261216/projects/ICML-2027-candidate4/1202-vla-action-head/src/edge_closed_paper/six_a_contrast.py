"""Paired v1 contrast for the same six DrivoR-referenced slots with alpha zero and one sixth."""
import json
import numpy as np
from six_components import T, OUT, rows

def main():
    native=T/'runtime/edge-target-explore/navhard-six-drivor/TEST/v1'
    soft,s,_=rows(native,'v1-e25-a17')
    hard,h,_=rows(native,'v1-e25-a00')
    roster,_,_=rows(T/'runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/native-v2','proposal-ensemble-se2-mean')
    ids=sorted(soft)
    assert set(ids)==set(hard)==set(roster)
    groups,idx,count=np.unique([roster[t]['log_name'].rsplit('_',2)[0] for t in ids],return_inverse=True,return_counts=True)
    vals=100*np.array([float(soft[t]['score'])-float(hard[t]['score']) for t in ids])
    assert np.isclose(vals.mean(),s-h,rtol=0,atol=1e-8) and len(groups)==44
    draw=np.random.default_rng(271674).multinomial(44,np.full(44,1/44),size=10000)
    ci=np.quantile((draw@np.bincount(idx,weights=vals))/(draw@count),[.025,.975]).tolist()
    summary={'one_sixth':s,'hard':h,'delta':float(vals.mean()),'ci95':ci,'scenes':len(ids),'recordings':len(groups),'paired_draws':10000}
    OUT.with_name('six-A-v1-matched.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
if __name__=='__main__':main()

