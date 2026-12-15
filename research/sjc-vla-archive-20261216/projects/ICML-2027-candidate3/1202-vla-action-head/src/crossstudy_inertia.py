"""Identify and rescore the exact standalone-history control already opened as part of a larger native study."""
import argparse
import sys
import numpy as np
from credit_inertia_select import no_ec
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn

NAMES={'base':'legal-credit-base-b00000','history-previous-vla':'legal-credit-base-b00050'}


def run(scope):
    approved=ROOT/'results/agentinput-credit-v1'/scope/'summary.json';opened=read(approved)
    if opened['status']!='PASS' or not opened['information'].startswith('only standard AgentInput'):
        raise ValueError('A complete originally released native control is required')
    original=ROOT/'cache/agentinput-inertia-v1'/scope/'predictions';other=ROOT/'runs/agentinput-credit-v1'/scope
    if read(original/'PASS.json')['strict_beta']!=.005:raise ValueError('Different official-input operating point')
    identity={}
    for n,k in NAMES.items():
        a=original/(n+'.npz');b=other/(k+'.npz')
        with np.load(a) as x,np.load(b) as y:
            ix={t:i for i,t in enumerate(y['token'])};order=[ix[t] for t in x['token']]
            if len(order)!=len(ix) or len(ix)!=len(y['token']):raise ValueError('Population differs')
            for var in ('action_id','poses'):np.testing.assert_array_equal(x[var],y[var][order])
            identity[n]={'observations':len(order),'action_ids_identical':True,'all_40_poses_identical':True,
                         'frozen_prediction':sha(a),'scored_prediction':sha(b)}
    folder=ROOT/'evidence/native/agentinput-credit-v1'/scope
    key={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[scope]
    rows={}
    for version in opened['results']:
        ds,tok,cases,group,sessions,roster=pn.cohort(key,version)
        fields=pn.score.V1_FIELDS if version=='v1.1' else pn.score.V2_FIELDS
        names=list(fields) if group is None else [*fields,'stage_one','stage_two']
        units=[sessions[t] for t in tok] if group is None else [str(i) for i in range(len(group))]
        native=pn.native_rows(folder/version,list(NAMES.values()),ds,version,tok);tables={};arrays={}
        for ref in native:
            tables[ref['name']]=pn.load_scores(ref,tok,cases,fields,group is not None).loc[tok]
            arrays[ref['name']]=pn.decode(ref,tok,cases,group,fields)
            expected=opened['results'][version]['individual_scores'][ref['name']]
            np.testing.assert_allclose(arrays[ref['name']][:,names.index('score')].mean(),expected,rtol=0,atol=1e-12)
        a,b=NAMES['history-previous-vla'],NAMES['base']
        rows[version]=pn.contrasts([arrays[a]],[arrays[b]],units,names,10000,20261202)
        if version=='v2.2':
            ua={}
            for k,df in tables.items():
                y=no_ec(df);ua[k]=y[:,None] if group is None else pn.groups(df.assign(score=y),group,('score',))
            cols=['noEC'] if group is None else ['noEC','stage_one','stage_two']
            rows['v2.2_noEC']=pn.contrasts([ua[a]],[ua[b]],units,cols,10000,20261202)
    out=ROOT/'results/independent-request-identity-v1';out.mkdir(exist_ok=True,parents=True)
    atomic_json(out/(scope+'.json'),{'status':'PASS','protocol':'official AgentInput','scope':scope,'observations':len(tok),
        'prediction_identity':identity,'source_release':sha(approved),'source':str(approved.relative_to(ROOT)),'native':rows})
    print(scope,len(tok),{v:r['score']['arm'] for v,r in rows.items() if 'score' in r},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);run(p.parse_args().scope)
