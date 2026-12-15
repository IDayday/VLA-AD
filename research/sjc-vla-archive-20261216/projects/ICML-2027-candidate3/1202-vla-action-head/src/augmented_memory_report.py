"""Report the fixed co-training x memory factorial at ordinary and standard per-request information."""
import argparse
from datetime import datetime,timezone
import sys
import numpy as np
from augmented_memory_scores import NAMES
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn


def main(a):
    folder=ROOT/f'evidence/native/augmented-memory-{a.scale}-v1'/a.split
    accepted=read(folder/'PASS.json')
    out=ROOT/f'results/augmented-memory-{a.scale}-v1'/a.split;out.mkdir(parents=True,exist_ok=True)
    mark=out/'first-analysis.json'
    if not mark.exists():atomic_json(mark,{'utc':datetime.now(timezone.utc).isoformat(),'native':sha(folder/'PASS.json'),'registered':sha(ROOT/'notes/simscale-with-memory.md')})
    scope={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[a.split]
    records={}
    names=['am-'+n+'-'+p for n in ['base',*NAMES] for p in ('none','request','online')]
    for v in accepted['versions']:
        split,tok,cases,mapping,sessions,roster=pn.cohort(scope,v)
        fields=pn.score.V1_FIELDS if v=='v1.1' else pn.score.V2_FIELDS;ms=list(fields) if mapping is None else [*fields,'stage_one','stage_two']
        if mapping is None:units=[sessions[t] for t in tok]
        else:
            from navhard_recording_clusters import parents
            units=[r['session'] for r in parents()[4]]
        values={s['name']:pn.decode(s,tok,cases,mapping,fields) for s in pn.native_rows(folder/v,names,split,v,tok)}
        compared={}
        for protocol in ('none','request','online'):
            left='am-joint-synthetic_both-'+protocol
            for ctrl in ('base','joint-extra_real','noec-synthetic_both','noec-extra_real'):
                right='am-'+ctrl+'-'+protocol
                d=pn.contrasts([values[left]],[values[right]],units,ms,4000,20261202)
                compared[left+'__'+right]={m:{('control' if i=='IL' else 'control_each_stream' if i=='IL_each_stream' else i):x for i,x in r.items()} for m,r in d.items()}
        scores={name:float(val[:,ms.index('score')].mean()) for name,val in values.items()}
        print(a.scale,a.split,v,[(p,round(100*scores['am-joint-synthetic_both-'+p],3)) for p in ('none','request','online')],flush=True)
        records[v]={'individual_scores':scores,'paired':compared,'observations':len(tok),'source_recordings':len(set(units)),
                   'official_groups':len(mapping) if mapping else None,'roster':roster}
    atomic_json(out/'summary.json',{'status':'PASS','scale':a.scale,'split':a.split,'results':records,'source':sha(folder/'PASS.json'),
      'information':{'none':'one independent official AgentInput','request':'own four official snapshots, prior from common base VLA',
                     'online':'chronological scheduling with previous action from this policy'}})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scale',choices=('small','full'),required=True);p.add_argument('--split',required=True);main(p.parse_args())
