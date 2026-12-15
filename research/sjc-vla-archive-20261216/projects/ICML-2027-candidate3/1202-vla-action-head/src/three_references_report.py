"""Read full native populations and isolate observation reconstruction from recurrent choice."""
import argparse
import sys
import numpy as np
from credit_inertia_select import no_ec
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from three_references import KEYS,OUT
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn


def run(scope):
    preds=OUT/scope;receipt=read(preds/'PASS.json')
    folder=ROOT/'evidence/native/three-references-v1'/scope;accept=read(folder/'PASS.json')
    if receipt['saved_predictions']!=sha(preds/'policies.json') or accept['status']!='PASS':raise ValueError('Missing registered actions')
    split={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[scope]
    results={}
    for v in accept['versions']:
        ds,tok,cases,mapping,sessions,roster=pn.cohort(split,v)
        fields=pn.score.V1_FIELDS if v=='v1.1' else pn.score.V2_FIELDS
        if mapping is None:units=[sessions[t] for t in tok];names=list(fields)
        else:
            from navhard_recording_clusters import parents
            units=[s['session'] for s in parents()[4]];names=[*fields,'stage_one','stage_two']
        data={};nong={}
        for ref in pn.native_rows(folder/v,KEYS,ds,v,tok):
            k=ref['name'];data[k]=pn.decode(ref,tok,cases,mapping,fields)
            if v=='v2.2':
                f=pn.load_scores(ref,tok,cases,fields,mapping is not None).loc[tok];y=no_ec(f)
                nong[k]=y[:,None] if mapping is None else pn.groups(f.assign(score=y),mapping,('score',))
        test={}
        for a,b in [('reconstructed-common','base'),('exact-base','base'),('actual-recurrent','base'),
                    ('exact-base','reconstructed-common'),('actual-recurrent','exact-base'),('actual-recurrent','reconstructed-common'),
                    ('reconstructed-all','reconstructed-common')]:
            comp=pn.contrasts([data[a]],[data[b]],units,names,6000,20261202)
            if nong:
                stats=pn.contrasts([nong[a]],[nong[b]],units,['noEC'] if mapping is None else ['noEC','noEC-stage_one','noEC-stage_two'],6000,20261202)
                comp.update(stats)
            test[a+'__'+b]={m:{('control' if k=='IL' else 'control_each_stream' if k=='IL_each_stream' else k):x for k,x in rr.items()} for m,rr in comp.items()}
        scores={k:float(x[:,names.index('score')].mean()) for k,x in data.items()}
        results[v]={'individual_scores':scores,'pairwise':test,'source_recordings':len(set(units)),'population':roster,'observations':len(tok)}
    output=ROOT/'results/three-references-v1'/scope;output.mkdir(exist_ok=True,parents=True)
    atomic_json(output/'summary.json',{'status':'PASS','scope':scope,'results':results,'native':sha(folder/'PASS.json'),
             'predictions':sha(preds/'PASS.json'),'references':receipt['exact_vs_reconstructed'],'rows':receipt['rows'],
             'native_edges':receipt['native_edges'],'root_count':receipt['common_roots'],'beta':receipt['beta']})
    print(scope,[(k,round(100*x,3)) for k,x in results['v2.2']['individual_scores'].items()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);run(p.parse_args().scope)
