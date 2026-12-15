"""Compare history reranking on official scored incoming pairs and requests with no adjacent evaluation row."""
import argparse
import sys
import numpy as np
from history_outcome_attribution import location,EC
from credit_inertia_select import no_ec
from history_sync_screen import summarize
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn


def main(panel,protocol):
    release,src,names=location(panel,protocol)
    key={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest'}[panel]
    split,tokens,cases,g,sessions,roster=pn.cohort(key,'v2.2')
    if g is not None:raise ValueError('Single-stage study only')
    units=np.array([sessions[t] for t in tokens])
    frames={r['name']:pn.load_scores(r,tokens,tokens,pn.score.V2_FIELDS,False).loc[tokens] for r in pn.native_rows(src,names,split,'v2.2',tokens)}
    base=frames['base'];edge=np.isfinite(base[EC].to_numpy());res={}
    for n in names[1:]:
        arm=frames[n]
        if not np.array_equal(edge,np.isfinite(arm[EC].to_numpy())):raise ValueError('Policy changes official observation eligibility')
        d={k:(arm[k]-base[k]).to_numpy() for k in ('score','ego_progress','no_at_fault_collisions','time_to_collision_within_bound')}
        d['noEC']=no_ec(arm)-no_ec(base)
        d['action_changed']=(arm.action_id!=base.action_id).to_numpy()
        results={}
        for tag,sel in [('incoming',edge),('boundary',~edge)]:
            results[tag]={'rows':int(sel.sum()),'recordings':len(np.unique(units[sel])),
                          'paired':{k:summarize(x[sel],units[sel]) for k,x in d.items()}}
        if not np.allclose(d['score'][~edge],d['noEC'][~edge],rtol=0,atol=2e-12):raise ValueError('Boundary score failed the native no-EC identity')
        res[n]=results
    out=ROOT/'results/boundary-outcomes-v1';out.mkdir(exist_ok=True,parents=True)
    atomic_json(out/(protocol+'-'+panel+'.json'),{'status':'PASS','scope':panel,'protocol':protocol,'roster':roster,
                'input':sha(release),'results':res,'conditional_on_native_incoming_edge':True})
    print(panel,protocol,[(n,*(round(100*x[k]['paired']['score']['mean'],3) for k in ('incoming','boundary'))) for n,x in res.items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);p.add_argument('--protocol',required=True);a=p.parse_args();main(a.scope,a.protocol)
