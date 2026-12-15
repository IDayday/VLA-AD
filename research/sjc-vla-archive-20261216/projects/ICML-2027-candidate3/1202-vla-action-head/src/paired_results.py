"""Reproduce native arm differences and intervals while keeping whole recordings together."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from pack_labels import atomic_json

ROOT = Path(__file__).resolve().parents[1]


def summary(path):
    return json.loads(path.read_text())


def load_records(directory,name):
    records=summary(directory/'summary.json')['policies'][name]
    file=directory/(name+'.csv')
    if hashlib.sha256(file.read_bytes()).hexdigest()!=records['csv_sha256']:
        raise ValueError(f'Invalid native results for {name}')
    with file.open() as stream:
        rows=list(csv.DictReader(stream))
    tokens=[r['token'] for r in rows]
    if len(set(tokens))!=len(tokens):raise ValueError('Duplicate scene outcomes')
    return records,{row['token']:row for row in rows}


def contrast(directory,arms,controls,sessions,rng,draws):
    arm_results=[load_records(directory,n) for n in arms]
    ctrl_results=[load_records(directory,n) for n in controls]
    tokens=sorted(arm_results[0][1])
    if any(set(rows)!=set(tokens) for _,rows in arm_results+ctrl_results):raise ValueError('Evaluation populations differ')
    session=np.array([sessions[t] for t in tokens]);unit,index=np.unique(session,return_inverse=True)
    size=np.bincount(index);resample=rng.integers(len(unit),size=(draws,len(unit)))
    fields=['score',*sorted(name for name in arm_results[0][0]['metrics'] if name!='score')]
    measures={}
    for key in fields:
        def array(results):
            values=[]
            for _,rows in results:
                col=[]
                for t in tokens:
                    v=rows[t].get(key,'')
                    col.append(float(v) if v not in (None,'','nan','NaN') else np.nan)
                values.append(np.array(col))
            return np.stack(values)
        x=array(arm_results);y=array(ctrl_results)
        if not np.array_equal(np.isfinite(x),np.isfinite(y)):raise ValueError(f'Matched eligibility differs for {key}')
        valid=np.all(np.isfinite(x)&np.isfinite(y),axis=0)
        if not valid.any():continue
        dx=x[:,valid].mean(0)-y[:,valid].mean(0)
        counts=np.bincount(index[valid],minlength=len(unit));sums=np.bincount(index[valid],weights=dx,minlength=len(unit))
        den=counts[resample].sum(1);ok=den>0;replicate=sums[resample].sum(1)[ok]/den[ok]
        measures[key]={'arm':float(x[:,valid].mean()),'control':float(y[:,valid].mean()),'difference':float(dx.mean()),
                       'ci95':np.quantile(replicate,[.025,.975]).tolist(),'eligible':int(valid.sum()),
                       'seed_differences':(x[:,valid]-y[:,valid]).mean(1).tolist()}
    return {'tokens':len(tokens),'recordings':len(unit),'paired_arms':arms,'paired_controls':controls,
            'estimand':'equal-scene and equal fixed-training-seed mean; percentile cluster bootstrap of whole source recordings',
            'metrics':measures}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',required=True);p.add_argument('--controls',nargs='+',required=True)
    p.add_argument('--seed',type=int,default=12022026);p.add_argument('--draws',type=int,default=4000)
    a=p.parse_args()
    if len(a.arms)!=len(a.controls):raise ValueError('Each model seed must have a matching comparator')
    manifest=json.loads(Path('/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json').read_text())
    sessions={r['token']:r['session'] for r in manifest['rows']}
    report={}
    for version in ['v1.1','v2.2']:
        report[version]=contrast(a.native/version,a.arms,a.controls,sessions,np.random.default_rng(a.seed),a.draws)
    a.out.parent.mkdir(parents=True,exist_ok=True);atomic_json(a.out,{'units':'fraction','draws':a.draws,'seed':a.seed,'versions':report})
    print({v: {k:r['metrics']['score'][k] for k in ['difference','ci95']} for v,r in report.items()})

if __name__=='__main__':main()
