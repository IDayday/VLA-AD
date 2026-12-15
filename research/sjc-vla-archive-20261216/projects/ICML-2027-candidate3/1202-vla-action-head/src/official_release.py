"""Release frozen native observations, formal stage outcomes, and source-matched intervals."""
from datetime import datetime,timezone
from pathlib import Path
import sys
import numpy as np

from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as paired

SPEC=ROOT/'configs/spatial_vlm-formal-v1/policy-specs.json'
OLD=ROOT/'configs/formal-controls-v1/policies.json'
NATIVE=ROOT/'evidence/native'
OUT=ROOT/'results/official-first-release-v1'
PRIMARY='spatial_vlm-projected-ensemble'
SEEDS=(1202,1203,1204)


def release_one(split,version,new,old):
    limit,_,threshold=('NAVTEST v1.1 PDMS',split,93.) if version=='v1.1' else (
                ('NAVTEST single-stage ePDMS',split,90.7) if split=='TEST' else ('NavHard two-stage ePDMS',split,45.))
    scope='navtest' if split=='TEST' else 'navhard'
    actual,tokens,cases,mapping,sessions,source=paired.cohort(scope,version)
    if actual!=split:raise ValueError('Wrong native population')
    fields=paired.score.V1_FIELDS if version=='v1.1' else paired.score.V2_FIELDS
    targets=list(fields) if mapping is None else [*fields,'stage_one','stage_two']
    units=[sessions[t] for t in tokens] if mapping is None else [f'{a}/{b}' for a,b in mapping]
    setups={'spatial-'+source:[f'spatial_vlm-{source}-s{s}' for s in SEEDS] for source in ('projected','command','global','mirrored')}
    ensembles={'spatial-'+source:f'spatial_vlm-{source}-ensemble' for source in ('projected','command','global','mirrored')}
    for label,name in [('conventional-executed','executed'),('conventional-nominal','nominal')]:
        setups[label]=[f'front--{name}-topk-s{s}--direct-k64' for s in SEEDS]
        ensembles[label]=f'front--{name}-topk-ensemble--direct-k64'
    all_streams={};means={};sources={}
    for label,names in setups.items():
        folder=(new if label.startswith('spatial-') else old)/version
        rows=paired.native_rows(folder,[*names,ensembles[label]],split,version,tokens)
        streams=[paired.decode(r,tokens,cases,mapping,fields) for r in rows]
        all_streams[label]=streams[:-1];all_streams[label+'-ensemble']=streams[-1:]
        for r,v in zip(rows,streams,strict=True):
            means[r['name']]={k:float(v[:,j].mean()) for j,k in enumerate(targets) if np.isfinite(v[:,j]).all()}
            sources[r['name']]={'path':r['path'],'csv_sha256':r['sha256']}
    il=paired.archive_rows(scope,version,'published')
    all_streams['published-IL']=[paired.decode(r,tokens,cases,mapping,fields) for r in il]
    ix=targets.index('score')
    replays={key:float(np.array(val)[:,:,ix].mean()) for key,val in all_streams.items()}
    intervals={}
    contrasts=[]
    for suffix in ('','-ensemble'):
        contrasts += [('spatial-projected'+suffix,r+suffix) for r in ('spatial-command','spatial-global','spatial-mirrored','conventional-executed')]
    contrasts += [(s,'published-IL') for s in ('spatial-projected','spatial-projected-ensemble','spatial-command-ensemble','conventional-executed-ensemble')]
    for a,b in contrasts:
        q=paired.contrasts(all_streams[a],all_streams[b],units,targets,4000,20261202)
        intervals[a+'__'+b]={k:{('control' if n=='IL' else 'control_each_stream' if n=='IL_each_stream' else n):x
                                 for n,x in v.items()} for k,v in q.items()}
    return {'metric':limit,'threshold_points':threshold,'units':'fraction','records':len(tokens),'blocks':len(set(units)),
            'primary':PRIMARY,'primary_score':means[PRIMARY]['score'],'primary_pass':100*means[PRIMARY]['score']>=threshold,
            'passing_frozen_policies':[name for name,v in means.items() if 100*v['score']>=threshold],
            'group_scores':replays,'per_policy':means,'paired_comparisons':intervals,'original_IL_archive':il,
            'raw_csv':sources,'roster':source}


def main():
    sub={'TEST':NATIVE/'spatial_vlm-test-sealed-v1','NAVHARD':NATIVE/'spatial_vlm-navhard-sealed-v1'}
    for split,folder in sub.items():
        c=read(folder/'COVERAGE.json')
        old=read(NATIVE/'formal-controls-sealed-v1'/split/'PASS.json')
        if (c['status']!='PASS' or old['status']!='PASS' or c['spec_sha256']!=sha(SPEC) or
                c['policies']!=16 or c['rows']!=({'TEST':12146,'NAVHARD':5912}[split])):
            raise ValueError('Missing a correctly bound sealed population')
    OUT.mkdir(parents=True,exist_ok=True)
    access=OUT/'first-access.json'
    if not access.exists():atomic_json(access,{'opened_utc':datetime.now(timezone.utc).isoformat(),'spatial_signature':sha(SPEC),
       'old_control_signature':sha(OLD),'registered_protocol':sha(ROOT/'notes/first-official-release.md'),
       'protocol_file':str(ROOT/'notes/first-official-release.md'),'selected_primary':PRIMARY})
    results={}
    for split,v in [('TEST','v1.1'),('TEST','v2.2'),('NAVHARD','v2.2')]:
        k=split+'-'+v
        results[k]=release_one(split,v,sub[split],NATIVE/'formal-controls-sealed-v1'/split)
        atomic_json(OUT/(k+'.json'),results[k])
        print(k,round(100*results[k]['primary_score'],4),results[k]['passing_frozen_policies'],flush=True)
    shared=set.intersection(*(set(x['per_policy']) for x in results.values()))
    counts={p:[k for k,x in results.items() if p in x['passing_frozen_policies']] for p in sorted(shared)}
    atomic_json(OUT/'summary.json',{'status':'PASS','selected_primary':PRIMARY,'primary_passed':counts[PRIMARY],
        'same_model_passing':counts,'benchmarks':{k:{z:x[z] for z in ('metric','records','blocks','primary_score','group_scores',
         'threshold_points','passing_frozen_policies')} for k,x in results.items()},'access':read(access)})


if __name__=='__main__':main()
