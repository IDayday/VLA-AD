"""Measure real held-source driving outcomes where longer visible history resolves an action ambiguity."""
import argparse
import numpy as np
from four_frame_replay import BETAS
from history_sync_screen import summarize
from pack_labels import atomic_json
from paired_results import load_records
from residual_panel import ROOT,read,sha


def main(a):
    legal=a.protocol=='standard';base=ROOT/'cache'/('legal-four-v1' if legal else 'four-frame-v1')/'TUNE-dev/predictions'
    source=ROOT/'evidence/native'/('legal-four-v1' if legal else 'four-frame-v1')/'TUNE-dev'
    if read(source/'PASS.json')['status']!='PASS':raise ValueError('Independent native evaluations incomplete')
    p=base/'diagnostics.npz'
    if read(base/'PASS.json')['diagnostics']!=sha(p):raise ValueError('Invalid history sensitivity')
    with np.load(p) as z:
        token=z['token'];act=z['chosen'];card=z['cardinality'];online=z['online'];eligible=(z['depth']>=3)&(z['first'][:,3]==0)
    manifest=read(ROOT/'cache/vlm-manifests/TUNE.json')['rows'];session_of={r['token']:r['session'] for r in manifest}
    sessions=np.array([session_of[t] for t in token]);result={}
    def stats(version,name):
        _,rows=load_records(source/version,name)
        if set(rows)!=set(token):raise ValueError('Mismatched native actions')
        fields=('score','ego_progress','no_at_fault_collisions','time_to_collision_within_bound')
        return {k:np.array([float(rows[t][k]) for t in token]) for k in fields}
    base_scores={v:stats(v,'four-snapshot-d0-b0000') for v in ('v1.1','v2.2')}
    for beta in (.005,.01,.04):
        b=BETAS.index(beta);one=act[:,1,1,b];three=act[:,1,3,b];zero=act[:,1,0,b]
        c1=card[:,1,1,b];c3=card[:,1,3,b]
        strata={'one_transition_suffices':c1==1,'three_resolve_and_change_action':(c1>1)&(c3==1)&(three!=zero),
                'three_resolve_and_keep_action':(c1>1)&(c3==1)&(three==zero),'unresolved_after_three':c3>1}
        if not np.all(np.stack(list(strata.values())).sum(0)[eligible]==1):raise ValueError('Window strata do not partition population')
        all_scores={}
        for v in ('v1.1','v2.2'):
            left=stats(v,f'four-snapshot-d3-b{round(beta*10000):04d}');right=stats(v,f'four-snapshot-d1-b{round(beta*10000):04d}')
            for m in left:
                all_scores[v+'/'+m+'/three_minus_zero']=left[m]-base_scores[v][m]
                all_scores[v+'/'+m+'/three_minus_one']=left[m]-right[m]
        grouped={}
        for k,flag in strata.items():
            use=eligible&flag
            if not use.any():grouped[k]={'n':0};continue
            group=sessions[use]
            grouped[k]={'n':int(use.sum()),'recordings':len(set(group)),'fraction':summarize(flag[eligible],sessions[eligible]),
               'three_differs_from_one':summarize(three[use]!=one[use],group),'three_matches_online':summarize(three[use]==online[use,b],group),
               'paired':{m:summarize(val[use],group) for m,val in all_scores.items()}}
        result[str(beta)]=grouped
    dest=ROOT/'results'/('nontrivial-memory-'+a.protocol+'-dev-v1.json')
    atomic_json(dest,{'status':'PASS','protocol':a.protocol,'full_development':len(token),'eligible_strata':int(eligible.sum()),
               'source_recordings':len(set(sessions[eligible])),'native':sha(source/'PASS.json'),'diagnostics':sha(p),'results':result})
    print(a.protocol,int(eligible.sum()),[(b,r['three_resolve_and_change_action']['n']) for b,r in result.items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--protocol',choices=('raw','standard'),required=True);main(p.parse_args())
