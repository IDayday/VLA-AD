"""Compare real complete v1 trajectories across the two sources of behavioral references."""
import json
import numpy as np
from six_components import BASE, OUT, T, rows

def main():
    human=json.loads((T/'runtime/edge-target-explore/human-same-anchor-ab/v1-accepted.json').read_bytes())['tested']
    external=json.loads((T/'runtime/edge-target-explore/navhard-six-drivor/accepted.json').read_bytes())['candidates']
    roster,_,_=rows(BASE/'native-v2','proposal-ensemble-se2-mean');ids=sorted(roster)
    groups,idx,count=np.unique([roster[t]['log_name'].rsplit('_',2)[0] for t in ids],return_inverse=True,return_counts=True)
    assert len(ids)==12146 and len(groups)==44
    draw=np.random.default_rng(271674).multinomial(44,np.full(44,1/44),size=10000)
    out={}
    for title,hr,dr in [('tuned_v1_readouts','e10-a00','v1-e25-a17'),('matched_e25_zero','e25-a00','v1-e25-a00'),
                        ('matched_e25_one_sixth','e25-a17','v1-e25-a17')]:
        hs,ds=human[hr],external[dr]['v1']
        h,hscore,hsha=rows((T/hs['native_receipt']).parent,hr)
        d,dscore,dsha=rows((T/ds['native_receipt']).parent,dr)
        assert set(h)==set(d)==set(ids) and (hsha,dsha)==(hs['forecast_sha256'],ds['forecast_sha256'])
        diff=100*np.array([float(h[t]['score'])-float(d[t]['score']) for t in ids])
        ci=np.quantile(draw@np.bincount(idx,weights=diff)/(draw@count),[.025,.975])
        assert np.isclose(diff.mean(),hscore-dscore,rtol=0,atol=1e-8)
        out[title]={'human_arm':hr,'drivor_arm':dr,'human_score':hscore,'drivor_score':dscore,
                    'difference':float(diff.mean()),'ci95':ci.tolist(),'human_native':hs,'drivor_native':ds,
                    'hyperparameters_matched':title.startswith('matched_')}
    dest=OUT.with_name('human-versus-drivor-v1.json')
    dest.write_text(json.dumps({'comparisons':out,'scenes':len(ids),'recordings':len(groups),'draws':10000,'seed':271674},indent=2)+'\n')
    print({k:(v['human_score'],v['drivor_score'],v['difference'],v['ci95']) for k,v in out.items()})
if __name__=='__main__':main()

