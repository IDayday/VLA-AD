"""Expand only development-admitted finite-history policies, using the same frozen controls on every target."""
import argparse
from pathlib import Path
import sys
import numpy as np
from pack_labels import atomic_json
from queue_credit_deploy import task
from residual_panel import ROOT,read,sha


def config(kind):
    legal=kind=='standard'
    return {'folder':'legal-four-v1' if legal else 'four-frame-v1',
            'emitter':'src/legal_four_emissions.py' if legal else 'src/four_frame_emissions.py',
            'replay':'src/legal_four_replay.py' if legal else 'src/four_frame_replay.py',
            'reg':'notes/standard-four-frame.md' if legal else 'notes/strict-four-frame-replay.md',
            'dev':'results/legal-four-v1/TUNE-dev.json' if legal else 'results/four-frame-dev-v1.json',
            'root':'c3-1202-legal-four-dev-results-v1' if legal else 'c3-1202-four-frame-dev-assessment-v1'}


def policies(dev):
    names=[]
    for mode in dev['eligible_formal']:
        names.append(f'four-{mode}-d0-b0000')
        for d in (1,2,3):names.append(dev['choices'][f'{mode}-{d}']['name'])
        if mode=='snapshot':
            for beta in sorted({.005,.01,dev['choices']['snapshot-3']['beta']}):
                names.append(f'four-snapshot-online-b{round(beta*10000):04d}')
    return list(dict.fromkeys(names))


def dispatch(kind):
    cfg=config(kind);dev=read(ROOT/cfg['dev']);jobs=[]
    if dev['status']!='PASS':raise ValueError('Incomplete source development assessment')
    eligible=dev['eligible_formal']
    output=ROOT/'results/four-followup-v1'/kind;output.mkdir(exist_ok=True,parents=True)
    if any(m not in ('reconstruct','snapshot') for m in eligible):raise ValueError('Unknown policy family')
    if eligible:
        for cohort in ('TUNE-confirmation','TEST','NAVHARD'):
            k='c3-1202-four-followup-'+kind+'-'+cohort.lower()
            folder='cache/'+cfg['folder']+'/'+cohort;out='evidence/native/four-followup-'+kind+'/'+cohort
            pred=folder+'/predictions'
            gen=task(k+'-emit-v1',16,54,215,12,['python','-B','-u',cfg['emitter'],'--scope',cohort],
                     [cfg['emitter'],cfg['reg'],'src/on_node.sh'],[],[cfg['dev']])
            replay=task(k+'-replay-v1',0,49,140,12,['python','-B','-u',cfg['replay'],'--scope',cohort,'--workers','46'],
                        [cfg['replay'],'src/on_node.sh'],[gen],[folder+'/PASS.json'])
            subset=task(k+'-subset-v1',0,2,6,10,['python','-B','-u','src/four_followup.py','subset','--kind',kind,'--cohort',cohort],
                        ['src/four_followup.py','src/on_node.sh'],[replay],[pred+'/PASS.json'])
            args=['python','-B','-u','src/eval_run.py','--split',cohort.split('-')[0],'--predictions',pred+'/selected.json',
                  '--out',out,'--workers','27','--shards','2']
            if cohort.startswith('TUNE'):args+=['--panel','evidence/native/tune-panels/confirmation.json']
            if cohort=='NAVHARD':args+=['--versions','v2.2']
            native=task(k+'-native-v1',0,59,205,12,args,['src/eval_run.py','src/native/score_many.py','src/on_node.sh'],[subset],[pred+'/SELECTED-PASS.json'])
            jobs.append(task(k+'-report-v1',0,3,18,10,['python','-B','-u','src/four_followup.py','report','--kind',kind,'--cohort',cohort],
                    ['src/four_followup.py','src/on_node.sh'],[native],[out+'/PASS.json']))
    atomic_json(output/'expansion.json',{'status':'PASS','decision':'EXPAND' if eligible else 'STOP','eligible':eligible,
                 'scores':policies(dev),'development':sha(ROOT/cfg['dev']),'target_report_jobs':jobs})
    print(kind,eligible,jobs,flush=True)


def subset_or_report(a):
    cfg=config(a.kind);dev=read(ROOT/cfg['dev']);names=policies(dev)
    pred=ROOT/'cache'/cfg['folder']/a.cohort/'predictions'
    if not names or read(pred/'PASS.json')['status']!='PASS':raise ValueError('No evaluated registered family')
    if a.phase=='subset':
        all_scores={s['name']:s for s in read(pred/'policies.json')['policies']}
        chosen=[]
        for name in names:
            s=all_scores[name];chosen.append({**s,'sha256':sha(Path(s['path']))})
        atomic_json(pred/'selected.json',{'policies':chosen})
        atomic_json(pred/'SELECTED-PASS.json',{'status':'PASS','development':sha(ROOT/cfg['dev']),'policies':sha(pred/'selected.json')})
        return
    sys.path.insert(0,str(ROOT/'src/native'))
    import paired_native as pn
    folder=ROOT/'evidence/native'/('four-followup-'+a.kind)/a.cohort
    source=read(folder/'PASS.json');recs={}
    scope={'TUNE-confirmation':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[a.cohort]
    for v in source['versions']:
        ds,tok,cases,mapping,sessions,roster=pn.cohort(scope,v)
        fields=pn.score.V1_FIELDS if v=='v1.1' else pn.score.V2_FIELDS
        if mapping is None:units=[sessions[t] for t in tok];metrics=list(fields)
        else:
            from navhard_recording_clusters import parents
            units=[j['session'] for j in parents()[4]];metrics=[*fields,'stage_one','stage_two']
        values={r['name']:pn.decode(r,tok,cases,mapping,fields) for r in pn.native_rows(folder/v,names,ds,v,tok)}
        pairs={}
        for mode in dev['eligible_formal']:
            left=dev['choices'][mode+'-3']['name']
            refs=[f'four-{mode}-d0-b0000',dev['choices'][mode+'-1']['name'],dev['choices'][mode+'-2']['name']]
            if mode=='snapshot':refs.append(f'four-snapshot-online-b{round(10000*dev["choices"]["snapshot-3"]["beta"]):04d}')
            for right in refs:
                d=pn.contrasts([values[left]],[values[right]],units,metrics,4000,20261202)
                pairs[left+'__'+right]={m:{('control' if k=='IL' else 'control_each_stream' if k=='IL_each_stream' else k):x for k,x in rr.items()} for m,rr in d.items()}
        recs[v]={'individual_scores':{n:float(u[:,metrics.index('score')].mean()) for n,u in values.items()},
                 'paired':pairs,'source_recordings':len(set(units)),'observations':len(tok),'roster':roster}
    out=ROOT/'results/four-followup-v1'/a.kind/a.cohort;out.mkdir(exist_ok=True,parents=True)
    atomic_json(out/'summary.json',{'status':'PASS','kind':a.kind,'split':a.cohort,'results':recs,
               'source':sha(folder/'PASS.json'),'selection':sha(ROOT/cfg['dev'])})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('register','dispatch','subset','report'))
    p.add_argument('--kind',choices=('standard','raw'),required=True);p.add_argument('--cohort');a=p.parse_args()
    if a.phase=='register':
        c=config(a.kind)
        task('c3-1202-four-followup-'+a.kind+'-dispatch-v1',0,2,8,9,
             ['python','-B','-u','src/four_followup.py','dispatch','--kind',a.kind],['src/four_followup.py',c['reg'],'src/on_node.sh'],
             [c['root']],[c['dev']])
    elif a.phase=='dispatch':dispatch(a.kind)
    else:subset_or_report(a)
