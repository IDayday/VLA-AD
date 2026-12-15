"""Assess standard-sensor replay quality, memory interval and matched one-step controls."""
import argparse
from pathlib import Path
import numpy as np
import sys
from credit_inertia_select import no_ec
from four_frame_emissions import MODES
from four_frame_replay import BETAS
from legal_four_emissions import BASE
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn


def run(a):
    scope=a.scope;split={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[scope]
    native=ROOT/'evidence/native/legal-four-v1'/scope;pred=BASE/scope/'predictions'
    seal=read(pred/'PASS.json')
    if read(native/'PASS.json')['status']!='PASS':raise ValueError('Full native population required')
    names=[z['name'] for z in read(pred/'policies.json')['policies']]
    tables={};means={};cluster=None
    for v in read(native/'PASS.json')['versions']:
        ds,tok,cases,mapping,sessions,roster=pn.cohort(split,v);fields=pn.score.V1_FIELDS if v=='v1.1' else pn.score.V2_FIELDS
        if mapping is None:cluster=[sessions[t] for t in tok];fields2=list(fields)
        else:
            from navhard_recording_clusters import parents
            cluster=[z['session'] for z in parents()[4]];fields2=[*fields,'stage_one','stage_two']
        tables[v]=(fields2,{})
        for s in pn.native_rows(native/v,names,ds,v,tok):
            k=s['name'];x=pn.decode(s,tok,cases,mapping,fields);tables[v][1][k]=x
            mean=means.setdefault(k,{})
            mean['pdms' if v=='v1.1' else 'epdms']=float(x[:,fields2.index('score')].mean())
            if v=='v2.2' and mapping is None:
                frame=pn.load_scores(s,tok,cases,fields,False).loc[tok,list(fields)]
                mean['noec']=float(no_ec(frame).mean())
                for m in ('no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress'):
                    mean[m]=float(frame[m].mean())
    source=ROOT/'results/legal-four-v1';source.mkdir(parents=True,exist_ok=True);lock=source/'development-selection.json'
    if scope=='TUNE-dev':
        choices={}
        for mode in MODES:
            baseline=means[f'four-{mode}-d0-b0000']
            for dep in (1,2,3):
                pool=[(f'four-{mode}-d{dep}-b{round(10000*b):04d}',b) for b in BETAS]
                eligible=[(k,b) for k,b in pool if means[k]['pdms']>=baseline['pdms']-.001 and means[k]['noec']>=baseline['noec']-.001]
                k,b=max(eligible,key=lambda z:(means[z[0]]['epdms'],-z[1]))
                choices[mode+'-'+str(dep)]={'name':k,'beta':b,'values':means[k]}
        record={'status':'PASS','choices':choices,'native':sha(native/'PASS.json'),'rule':sha(ROOT/'notes/standard-four-frame.md')}
        if lock.exists() and read(lock)!=record:raise ValueError('Development selection changed')
        if not lock.exists():atomic_json(lock,record)
    choices=read(lock)['choices'];effects={};admit=[]
    for mode in MODES:
        left=choices[mode+'-3']['name'];right=choices[mode+'-1']['name'];effects[mode]={}
        for v,(fields,tab) in tables.items():
            s=pn.contrasts([tab[left]],[tab[right]],cluster,fields,4000,20261202)
            effects[mode][v]={m:{('control' if k=='IL' else 'control_each_stream' if k=='IL_each_stream' else k):val for k,val in r.items()} for m,r in s.items()}
        if scope=='TUNE-dev' and effects[mode]['v2.2']['score']['difference']>=.002:admit.append(mode)
    with np.load(pred/'diagnostics.npz') as z:
        ok=(z['depth']>=3)&(z['first'][:,3]==0)
        agree={str(b):{'all_initial_actions_coalesce':float((z['cardinality'][ok,1,3,i]==1).mean()),
                    'point_matches_online':float((z['chosen'][ok,1,3,i]==z['online'][ok,i]).mean()),'evaluated':int(ok.sum())}
                for i,b in enumerate(BETAS)} if ok.any() else {}
    target=source/(scope+'.json')
    atomic_json(target,{'status':'PASS','scope':scope,'deployable_scores':means,'paired_three_vs_one':effects,
              'eligible_formal':admit,'choices':choices,'standard_inputs':seal,'true_snapshot_online':agree,'operating_points':sha(lock)})
    print(scope,admit,[(k,round(100*means[d['name']]['epdms'],3)) for k,d in choices.items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);run(p.parse_args())
