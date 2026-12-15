"""Keep all NAVHARD group weights and resample parent recordings shared by different benchmark groups."""
import argparse
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pair


def parents():
    split,tok,cases,mapping,_,source=pair.cohort('navhard','v2.2')
    raw=read(Path(source['population']['path']))
    hard={r['token']:r for r in raw['cases']}
    test=ROOT/'cache/vlm-manifests/TEST.json';bylog={r['log_name']:r['session'] for r in read(test)['rows']}
    info=[]
    for (now,old),children in mapping.items():
        a,b=hard[now],hard[old]
        if a['synthetic'] or b['synthetic'] or a['log_name']!=b['log_name'] or a['log_name'] not in bylog:raise ValueError('Missing parent recording identity')
        s=bylog[a['log_name']]
        if s!=a['log_name'].rsplit('_',2)[0]:raise ValueError('Log segmentation convention differs')
        info.append({'current':now,'previous':old,'log':a['log_name'],'session':s,'branch_pairs':len(children)})
    if len(info)!=225 or len({r['session'] for r in info})!=34:raise ValueError('Official group mapping changed')
    return split,tok,cases,mapping,info,source


def result(tag,directory,arm,control,archive=False):
    split,tok,cases,mapping,meta,source=parents()
    fields=pair.score.V2_FIELDS;names=[*fields,'stage_one','stage_two']
    grab=lambda d,ps:[pair.decode(r,tok,cases,mapping,fields) for r in pair.native_rows(d,ps,split,'v2.2',tok)]
    a=grab(directory,arm)
    b=[pair.decode(r,tok,cases,mapping,fields) for r in pair.archive_rows('navhard','v2.2','published')] if archive else grab(control[0],control[1])
    outcomes={}
    for unit in ('current','log','session'):
        rows=pair.contrasts(a,b,[r[unit] for r in meta],names,8000,20261202)
        outcomes[unit]={m:{('control' if k=='IL' else 'control_each_stream' if k=='IL_each_stream' else k):v for k,v in x.items()} for m,x in rows.items()}
    out=ROOT/'results/navhard-recording-sensitivity-v1';out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/(tag+'.json'),{'status':'PASS','units':{k:len(set(r[k] for r in meta)) for k in ('current','log','session')},
                 'groups_per_recording':dict(Counter(r['session'] for r in meta)),'parent_manifest':source,
                 'arm':arm,'control':'published five-stream IL' if archive else control[1],'effect':outcomes})
    print(tag,[(u,round(100*x['score']['difference'],3),[round(100*a,3) for a in x['score']['ci95']]) for u,x in outcomes.items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag');p.add_argument('--dir',type=Path);p.add_argument('--arm',nargs='+')
    p.add_argument('--control-dir',type=Path);p.add_argument('--control',nargs='+');p.add_argument('--originals',action='store_true');a=p.parse_args()
    if a.originals:
        native=ROOT/'evidence/native'
        f=native/'spatial_vlm-navhard-sealed-v1/v2.2';c=native/'formal-controls-navhard-sealed-v1/v2.2'
        prior=read(ROOT/'results/official-first-release-v1/NAVHARD-v2.2.json')
        name=next(k for k,d in prior['raw_csv'].items() if 'executed' in k and 'ensemble' in k)
        c=Path(prior['raw_csv'][name]['path']).parent
        result('spatial-vs-published',f,['spatial_vlm-projected-ensemble'],None,True)
        result('spatial-vs-conventional',f,['spatial_vlm-projected-ensemble'],(c,[name]))
        result('spatial-vs-command',f,['spatial_vlm-projected-ensemble'],(f,['spatial_vlm-command-ensemble']))
        syn=native/'cotrain-formal-20k-v1/NAVHARD/v2.2'
        result('20k-synthetic-vs-extra-real',syn,['cotrain-synthetic_both-ensemble'],(syn,['cotrain-extra_real-ensemble']))
    else:result(a.tag,a.dir,a.arm,(a.control_dir or a.dir,a.control))
