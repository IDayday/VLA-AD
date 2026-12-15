"""Compare frozen policies on fully observed official AgentInput with recording-paired native scores."""
import argparse
from datetime import datetime,timezone
import sys,numpy as np
from agentinput_credit import INPUT,PARAM
from credit_action_scores import FAMILIES
from credit_history_combine import key
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn


def run(scope):
    nd=ROOT/'evidence/native/agentinput-credit-v1'/scope;accept=read(nd/'PASS.json')
    out=ROOT/'results/agentinput-credit-v1'/scope;out.mkdir(parents=True,exist_ok=True)
    if accept['status']!='PASS':raise ValueError('Incomplete legal-input results')
    src=read(PARAM);choices=src['choices']
    opened=out/'first-analysis.json'
    if not opened.exists():atomic_json(opened,{'utc':datetime.now(timezone.utc).isoformat(),'training_and_dev':sha(PARAM),'native':sha(nd/'PASS.json')})
    spec={}
    for mode in ('transferred','matched','zero'):
        for family in ('base',*FAMILIES):
            for suf in (('',) if family=='base' else ('','-ensemble')):
                n=family+suf
                beta=choices[n]['beta'] if mode=='transferred' else .005 if mode=='matched' else 0.
                variants=[n] if family=='base' or suf else [f'{family}-s{s}' for s in (1202,1203,1204)]
                spec[mode+'/'+n]=['legal-credit-'+s+'-'+key(beta) for s in variants]
    names=sorted({i for ns in spec.values() for i in ns});outcomes={}
    cohort={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[scope]
    for v in accept['versions']:
        split,tok,cases,map_,sessions,roster=pn.cohort(cohort,v)
        fields=pn.score.V1_FIELDS if v=='v1.1' else pn.score.V2_FIELDS
        ms=list(fields) if map_ is None else [*fields,'stage_one','stage_two']
        if map_ is None:units=[sessions[t] for t in tok]
        else:
            from navhard_recording_clusters import parents
            units=[r['session'] for r in parents()[4]]
        streams={s['name']:pn.decode(s,tok,cases,map_,fields) for s in pn.native_rows(nd/v,names,split,v,tok)}
        groups={n:[streams[i] for i in chunks] for n,chunks in spec.items()}
        means={k:float(np.asarray(arr)[:,:,ms.index('score')].mean()) for k,arr in groups.items()}
        tests={}
        for mode in ('transferred','matched','zero'):
            for suff in ('','-ensemble'):
                for f,g in [('joint'+suff,src['strong_comparator']['strongest'+suff]),('joint'+suff,'base'),('random'+suff,'base'),
                            ('joint'+suff,'noec'+suff)]:
                    left=mode+'/'+f;right=mode+'/'+g
                    r=pn.contrasts(groups[left],groups[right],units,ms,4000,20261202)
                    tests[left+'__'+right]={m:{('control' if i=='IL' else 'control_each_stream' if i=='IL_each_stream' else i):x for i,x in d.items()} for m,d in r.items()}
        outcomes[v]={'means':means,'paired':tests,'observations':len(tok),'bootstrap_source_recordings':len(set(units)),
              'official_groups':len(map_) if map_ is not None else None,'roster':roster,'individual_scores':{n:float(arr[:,ms.index('score')].mean()) for n,arr in streams.items()}}
        print(scope,v,{k:round(100*means['transferred/'+k],3) for k in ('base','joint-ensemble','random-ensemble')},flush=True)
    atomic_json(out/'summary.json',{'status':'PASS','scope':scope,'information':'only standard AgentInput and predetermined public rig constants',
                  'observation_receipt':sha(INPUT/scope/'current/PASS.json'),'choices':sha(PARAM),'results':outcomes})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True,choices=('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'));run(p.parse_args().split)
