"""Materialize complete model specifications and select development operating points across seeds."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import re
import numpy as np

from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def family_rows(study_path,metrics_path,clean=False):
    raw=json.loads((study_path/'policies.json').read_text())['policies']
    v1=json.loads((metrics_path/'v1.1/summary.json').read_text())['policies']
    v2=json.loads((metrics_path/'v2.2/summary.json').read_text())['policies']
    groups=defaultdict(list)
    for item in raw:
        name=item['name']; run,mode=name.split('--');family,seed=run.rsplit('-s',1)
        scores=100*np.array([v1[name]['score'],v2[name]['score']])
        groups[(family,mode)].append((int(seed),scores,item))
    return groups


def head_spec(study,items,name,clean=False):
    members=[];published=not clean; kind='clean' if clean else 'public';budget=64;prior=.025
    for seed,scores,row in items:
        run,mode=row['name'].split('--'); local=study/run
        if published:
            weights=Path(row['checkpoint']);budget=int(row['K']);prior=float(row['prior'])
            transport=row['transport']
            if transport!='none':kind='transport'
        else:
            weights=local/'best.pt';budget=int(re.search(r'k(\d+)$',mode)[1]);transport='none'
        member={'seed':seed,'weights':str(weights.resolve()),'sha256':sha(weights)}
        if transport!='none':
            path=(local/f'transport-{transport}.pt').resolve();member.update(readout=str(path),readout_sha256=sha(path))
        members.append(member)
    spec={'name':name,'kind':kind,'budget':budget,'prior':prior,'members':members}
    if clean:
        spec['geometry_file']=str(ROOT/'cache/clean-execution/geometry.npz')
    else:
        spec['cells']=str(ROOT/'cache/cells256.npz');spec['table']=str(ROOT/'cache/tracking-native-v22')
    return spec


def choose_group(groups,family,modes,seeds):
    options=[]
    for (f,m),rows in groups.items():
        if f!=family or m not in modes:continue
        rows=sorted((z for z in rows if z[0] in seeds),key=lambda z:z[0]);vals=np.array([z[1] for z in rows])
        if [z[0] for z in rows]!=list(sorted(seeds)):continue
        means=vals.mean(axis=0);k=int(re.search(r'k(\d+)',m)[1]);
        rank=(min(means-[93.,90.7]),means.sum(),-k)
        options.append((rank,m,rows,means.tolist()))
    if not options:raise ValueError(f'Missing matched configuration {family} {modes} {seeds}')
    return max(options,key=lambda z:z[0])


def dev_ensembles(study,metrics,out,tag,clean=False):
    groups=family_rows(study,metrics,clean);specs=[];chosen=[];seeds=(1202,1203,1204)
    if clean:
        candidates=[('executed-fill-20k',['dev-all-k4','dev-all-k8','dev-all-k16','dev-all-k32'],'ef'),
                    ('nominal-fill-20k',['dev-all-k4','dev-all-k8','dev-all-k16','dev-all-k32'],'nf'),
                    ('executed-dense-20k',['dev-all-k8'],'dense')]
    else:
        candidates=[('executed-executed',['base-k64','base-k64-prior10','base-k64-prior50'],'exec'),
                    ('executed-executed',['fill-executed-k16','fill-executed-k64'],'fill'),
                    ('nominal-topk',['base-k64','base-k64-prior10','base-k64-prior50'],'nominal'),
                    ('executed-topk',['base-k64'],'et'),('nominal-nominal',['base-k64'],'nn')]
    for family,modes,short in candidates:
        _,mode,rows,means=choose_group(groups,family,modes,seeds);name=f'{tag}-{short}'
        specs.append(head_spec(study,rows,name+'-ensemble',clean))
        for seed,values,row in rows:
            specs.append(head_spec(study,[(seed,values,row)],name+f'-s{seed}',clean))
        chosen.append({'name':name,'family':family,'mode':mode,'mean_development':means,'seeds':seeds})
    atomic_json(out,{'policies':specs,'selection':chosen,'data':'development panel only'})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True);parser.add_argument('--metrics',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--tag',required=True);parser.add_argument('--clean',action='store_true')
    args=parser.parse_args();args.out.parent.mkdir(parents=True,exist_ok=True)
    dev_ensembles(args.study,args.metrics,args.out,args.tag,args.clean)
