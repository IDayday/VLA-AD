"""Compare request reconstruction and persistent replanning at exactly the same binary penalty."""
import argparse
import sys
from collections import defaultdict
import numpy as np
import pandas as pd
from credit_inertia_select import GATES,no_ec
from history_outcome_attribution import EC,location,raw_states
from history_sync_screen import summarize
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from tracking_geometry import activate_runtime
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn


def main(scope):
    key={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest'}[scope]
    reg=ROOT/'notes/matched-history-terms.md';release,src,_=location(scope,'standard')
    spec=read(ROOT/'runs/metric-first-history-v1'/scope/'PASS.json')['weights']
    if spec['history-previous-vla'][1]!=.01 or spec['online-memory'][0]!=.01:raise ValueError('Expected matched strengths')
    names=('base','request-metric-first','online-constrained')
    activate_runtime('v2.2',ROOT/'cache/native/runtime')
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
    ds,tokens,cases,groups,sessions,roster=pn.cohort(key,'v2.2')
    ordered=read(src/'seal.json')['tokens']
    if groups or set(ordered)!=set(tokens) or len(ordered)!=len(tokens):raise ValueError('Unexpected population')
    lookup={t:i for i,t in enumerate(ordered)};unit=np.asarray([sessions[t] for t in ordered])
    states,meta=raw_states(src,ordered,names)
    frames={n['name']:pn.load_scores(n,tokens,tokens,pn.score.V2_FIELDS,False).loc[ordered] for n in pn.native_rows(src,names,ds,'v2.2',tokens)}
    clock=meta.start_time.to_numpy();by_gap=defaultdict(list)
    for t,p in infer_start_adjacent_mapping(meta).items():
        i,j=lookup[p],lookup[t];gap=clock[j]-clock[i]
        if not 0<gap<.55:raise ValueError('Unexpected edge')
        by_gap[round(gap/.1)].append((i,j))
    def mixed(p,c):
        f=frames[c];u=no_ec(f);g=f[list(GATES)].prod(1).to_numpy();value=u.copy();ec=np.full(len(u),np.nan)
        for dx,pairs in by_gap.items():
            for b in range(0,len(pairs),384):
                i,j=np.asarray(pairs[b:b+384]).T;current=states[c][j,:-dx]
                e=ego_is_two_frame_extended_comfort(current,states[p][i,dx:],.1*np.arange(current.shape[1]))
                ec[j]=e;value[j]=.875*u[j]+.125*g[j]*e
        if p==c:
            np.testing.assert_allclose(ec,f[EC].to_numpy(),atol=0,rtol=0,equal_nan=True)
            np.testing.assert_allclose(value,f.score.to_numpy(),atol=2e-12,rtol=0)
        return value
    z=mixed(names[0],names[0]);terms={};summary={}
    for m in names[1:]:
        v=mixed(m,m)-z;cur=mixed('base',m)-z;prev=mixed(m,'base')-z
        terms[m]={'total':v,'current_alone':cur,'previous_alone':prev,'interaction':v-cur-prev,'noEC':no_ec(frames[m])-no_ec(frames['base'])}
        summary[m]={k:summarize(x,unit) for k,x in terms[m].items()}
    delta={k:terms[names[2]][k]-terms[names[1]][k] for k in terms[names[2]]}
    np.testing.assert_allclose(delta['total'],delta['current_alone']+delta['previous_alone']+delta['interaction'],rtol=0,atol=1e-14)
    d=ROOT/'results/matched-history-terms-v1';d.mkdir(exist_ok=True,parents=True)
    stat={n:summarize(x,unit) for n,x in delta.items()}
    atomic_json(d/(scope+'.json'),{'status':'PASS','scope':scope,'rows':len(ordered),'recordings':len(set(unit)),
        'beta':.01,'first_registration':sha(reg),'native':sha(release),'observed_controls':summary,'online_minus_request':stat})
    print(scope,{n:round(100*x['mean'],3) for n,x in stat.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);main(p.parse_args().scope)
