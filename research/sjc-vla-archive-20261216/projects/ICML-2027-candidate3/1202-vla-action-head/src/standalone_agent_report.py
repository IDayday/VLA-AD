"""Evaluate native scores for calls to the actual AbstractAgent API with a fixed head batch shape."""
import argparse
import sys
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn


def run(scope):
    pred=ROOT/'runs/standalone-agent-v1'/scope;proof=read(pred/'PASS.json')
    native=ROOT/'evidence/native/standalone-agent-v1'/scope;receipt=read(native/'PASS.json')
    old=ROOT/'evidence/agentinput-inertia-v1'/('opened-'+scope+'.json')
    if receipt['status']!='PASS' or read(old)['status']!='PASS':raise ValueError('Both independent runs must be verified')
    name={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[scope]
    output={}
    for v in receipt['versions']:
        ds,tok,cases,group,session,roster=pn.cohort(name,v)
        fields=pn.score.V1_FIELDS if v=='v1.1' else pn.score.V2_FIELDS
        if group is None:units=[session[t] for t in tok];ms=list(fields)
        else:
            from navhard_recording_clusters import parents
            units=[r['session'] for r in parents()[4]];ms=[*fields,'stage_one','stage_two']
        a=pn.native_rows(native/v,['standalone'],ds,v,tok)[0];ours=pn.decode(a,tok,cases,group,fields)
        control=ROOT/'evidence/native/agentinput-inertia-v1'/scope/v
        comp={}
        for s in pn.native_rows(control,['base','history-previous-vla'],ds,v,tok):
            other=pn.decode(s,tok,cases,group,fields)
            if proof['different_vs_batched']==0 and s['name']=='history-previous-vla':
                np.testing.assert_allclose(ours,other,rtol=0,atol=1e-12,equal_nan=True)
            d=pn.contrasts([ours],[other],units,ms,4000,20261202)
            comp[s['name']]={m:{('control' if k=='IL' else 'control_each_stream' if k=='IL_each_stream' else k):q
                             for k,q in x.items()} for m,x in d.items()}
        output[v]={'individual_scores':{'standalone':float(ours[:,ms.index('score')].mean())},'paired':comp,
                   'source_recordings':len(set(units)),'population':roster}
    dest=ROOT/'results/standalone-agent-v1'/scope;dest.mkdir(exist_ok=True,parents=True)
    atomic_json(dest/'summary.json',{'status':'PASS','scope':scope,'results':output,'native':sha(native/'PASS.json'),
          'observation_count':proof['observations'],'physical_differences_vs_batched':proof['different_vs_batched'],
          'standalone_receipt':sha(pred/'PASS.json'),'original_batched_native':sha(old)})
    print(scope,{v:r['individual_scores'] for v,r in output.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);run(p.parse_args().scope)
