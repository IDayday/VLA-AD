"""Pair the two supervision positions on the actual native NAVSIM scoring rows."""

from pathlib import Path
import sys

from causal_interpolation_audit import interval
from executed_readout_evaluation import B, EVAL, NAMES, OUT, POLICY, bind, summary
from gtrs_teacher_source import digest,read,write

import pandas as pd


def run():
    summary()
    output=read(EVAL/'complete.json')
    p=EVAL/'native-v2'
    v=read(p/'complete.json')
    clean=read(B/'native-clean-v1-verified.json')
    l=Path(clean['native']).parent
    model=next(iter(v['models']))
    nat=pd.read_csv(p/model/'per-scene.csv.gz',dtype={'token':str}).set_index('token').sort_index()
    logs=nat['log_name'].str.rsplit('_',n=2).str[0]
    comparison={}
    for protocol,folder in (('v1',EVAL/'native-v1'),('v2',p),('source-clean-v1',l)):
        r=read(folder/'complete.json')
        q=read(B/'matched-geometry.json')['same_clean_recordings']
        matrix={}
        for arm,name in (('teacher',NAMES[:2]),('recorded',NAMES[2:])):
            direct,issued=name
            cases={}
            for key in (direct,issued):
                pth=folder/key/'per-scene.csv.gz'
                if digest(pth)!=r['models'][key]['files_sha256'][pth.name]:
                    raise ValueError('Mismatch to native per-scene outcome')
                cases[key]=pd.read_csv(pth,dtype={'token':str}).set_index('token').sort_index()
            x,y=cases[issued],cases[direct]
            if not x.index.equals(y.index):
                raise ValueError('Changed native paired scene results')
            groups=[q[token] for token in x.index] if protocol=='source-clean-v1' else logs.loc[x.index].to_numpy()
            matrix[arm]={'same_label_issued_minus_reference':interval((x['score']-y['score']).to_numpy()*100,groups),
                'rows':len(x),'native_submetric_delta_pp':{k:100*float((x[k]-y[k]).mean()) for k in
                  ('drivable_area_compliance','no_at_fault_collisions','ego_progress') if k in x}}
        comparison[protocol]=matrix
    write(EVAL/'matched-training-placement.json',{'native_pairwise':comparison,'original_protocol_summary':bind(EVAL/'complete.json'),
          'source_held_native_and_geometry':{'clean':bind(B/'native-clean-v1-verified.json'),'geometry':bind(B/'matched-geometry.json')},
          'four_actually_deployed_actors':bind(POLICY),'native_HUG_candidates':output['B_eligible'],'official_WOD':bind(OUT/'WOD/complete.json')})
    print(comparison,flush=True)

if __name__=='__main__':
    run()
