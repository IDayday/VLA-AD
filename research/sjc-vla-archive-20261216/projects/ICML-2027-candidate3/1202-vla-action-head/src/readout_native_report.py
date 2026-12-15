"""Recheck complete native records and paired comparisons for validation-frozen readouts."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import sys

import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn


def main(args):
    run=ROOT/'runs/policy-credit-real-v1'/args.split
    directory=ROOT/'evidence/native/policy-credit-real-v1'/args.split
    acceptance=read(directory/'PASS.json')
    choices=read(run/'PASS.json')
    selected=ROOT/'evidence/policy-credit-v1/selection.json'
    if choices['selection']!=sha(selected) or acceptance['status']!='PASS':raise ValueError('Missing fitted registration or native outcomes')
    result=ROOT/'results/policy-credit-real-v1'/args.split;result.mkdir(parents=True,exist_ok=True)
    stamp=result/'first-analysis.json'
    if not stamp.exists():atomic_json(stamp,{'utc':datetime.now(timezone.utc).isoformat(),'native':sha(directory/'PASS.json'),'selection':sha(selected)})
    scope={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[args.split]
    families=[p['name'] for p in choices['families']]
    winner=read(selected)['controls'];stats={}
    for version in acceptance['versions']:
        split,tokens,cases,mapping,sessions,source=pn.cohort(scope,version)
        fields=pn.score.V1_FIELDS if version=='v1.1' else pn.score.V2_FIELDS
        names=list(fields) if mapping is None else [*fields,'stage_one','stage_two']
        unit=[sessions[t] for t in tokens] if mapping is None else [f'{a}/{b}' for a,b in mapping]
        sets={}
        def fetch(arms):
            return [pn.decode(s,tokens,cases,mapping,fields) for s in pn.native_rows(directory/version,arms,split,version,tokens)]
        sets['base']=fetch(['credit-base'])
        for k in families:
            sets[k]=fetch([f'credit-{k}-s{s}' for s in [1202,1203,1204]])
            sets[k+'-ensemble']=fetch(['credit-'+k+'-ensemble'])
        score={k:float(np.asarray(v)[:,:,names.index('score')].mean()) for k,v in sets.items()}
        pairs={}
        for suffix in ('','-ensemble'):
            for second in ['base',winner['strongest'+suffix],'noec'+suffix,'incoming'+suffix,'slot'+suffix]:
                key='joint'+suffix+'__'+second
                values=pn.contrasts(sets['joint'+suffix],sets[second],unit,names,4000,20261202)
                pairs[key]={k:{('control' if i=='IL' else 'control_each_stream' if i=='IL_each_stream' else i):v
                               for i,v in d.items()} for k,d in values.items()}
        stats[version]={'policy_family_means':score,'paired':pairs,'units':len(set(unit)),'observations':len(tokens),'roster':source}
        print(args.split,version,'base/joint/strong-ensemble:',*[round(100*score[k],3) for k in ('base','joint-ensemble',winner['strongest-ensemble'])],flush=True)
    atomic_json(result/'summary.json',{'status':'PASS','split':args.split,'validation_selection':sha(selected),
         'training_hold_research_gate':read(ROOT/'evidence/policy-credit-v1/hold.json')['research_pass'],'scores':stats})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'),required=True);main(p.parse_args())
