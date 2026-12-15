"""Reconcile the completed GTRS B with the original same-scene native controls."""

import csv
from pathlib import Path

from navsafe_expert_comparison import EXPERT_NAMES, ROOT, verify
from navsafe_hard_reference import OLD_NAMES
from navsafe_runner import read, sha, write
from submit_campaign import BASELINE
from ungated_navsafe_decomposition import differences, row_outcomes, summary
from ungated_results import NAV_CASES

GTRS=ROOT/'gtrs-final-eligible'
DEST=GTRS/'matched-full'
OLD=ROOT/'registered-transfer/target-v2-e80-a50'
CANDIDATE='gtrs-joint-a20'
PRIOR='target-v2-e80-a50'


def paired():
    certificate=read(DEST/'complete.json')
    previous=read(OLD/'matched-full/complete.json')
    for window,proof in ((DEST,certificate),(OLD/'matched-full',previous)):
        if proof['scenes']!=280 or proof['scored']!=280 or sha(window/'paired-scenes.csv')!=proof['csv']:
            raise ValueError('Need the complete original matched official phase')
    lock=read(ROOT/'freeze.json')
    physical={k:v for k,v in lock.items() if k!='frozen_weights'}
    for window in (OLD,GTRS):
        if {k:v for k,v in read(window/'freeze.json').items() if k!='frozen_weights'}!=physical:
            raise ValueError(f'Shared physical configuration has drifted: {window}')
    source={r['token']:r for r in lock['rows']}
    current=verify(GTRS,NAV_CASES,(CANDIDATE,))
    controls={
        'winner':verify(ROOT,OLD_NAMES,BASELINE),
        'expert':verify(ROOT,EXPERT_NAMES,('expert',)),
        PRIOR:verify(OLD,NAV_CASES,(PRIOR,)),
    }
    output={}
    input_rows=[]
    for arm,control in controls.items():
        if set(source)!=set(current) or set(source)!=set(control):
            raise ValueError('Mismatched locked real 280 scene population')
        native=[]
        for token,case in source.items():
            a,b=current[token][CANDIDATE],control[token][arm]
            if a['observed']['first']!=b['observed']['first']:
                raise ValueError(f'Original causal replay differed for {token}/{arm}')
            x,y=row_outcomes(a),row_outcomes(b)
            native.append({'scene':token,'source_recording':case['source_recording'],'reconstruction':case['log'],
                           'reference':arm,'edited':case['edited'],'ungated':x,'baseline':y,'differences':differences(x,y)})
        phases={'full':native,'edited':[x for x in native if x['edited']],
                'unedited':[x for x in native if not x['edited']]}
        output[arm]={}
        for scope,rows in phases.items():
            v=summary(rows)
            v['native_means'][CANDIDATE]=v['native_means'].pop('ungated')
            for values in v['binary'].values():
                values['candidate_count']=values.pop('ungated_count')
                values['candidate_only']=values.pop('ungated_only')
            for matching in v['termination_pair_counts']:
                matching['candidate']=matching.pop('ungated')
            output[arm][scope]=v
        expected=((certificate['ds']-previous['ds']) if arm==PRIOR else certificate['same_scene'][arm]['mean_delta'])
        if abs(output[arm]['full']['paired_mean_delta']['ds']-expected)>1e-9:
            raise ValueError('Decomposition was not reconciled to the official headline')
        input_rows.extend(native)
    target=DEST/'native-score-decomposition-scenes.csv'
    with target.open('w',newline='') as stream:
        cols=('scene','source_recording','reconstruction','edited','reference')
        def format(row):
            x={k:row[k] for k in cols}
            for name,alias in (('ungated','candidate'),('baseline','baseline'),('differences','difference')):
                x.update({f'{alias}_{k}':v for k,v in row[name].items()})
            return x
        writer=csv.DictWriter(stream,fieldnames=list(format(input_rows[0])))
        writer.writeheader()
        writer.writerows(format(row) for row in input_rows)
    write(DEST/'native-score-decomposition.json',{'official_source_result':sha(DEST/'complete.json'),
          'prior_stage_B_result':sha(OLD/'matched-full/complete.json'),'scope':280,'candidate':CANDIDATE,
          'formula':'Symmetric progress and penalty-factor DS decomposition in the native units, with evaluator rounding residual.',
          'original_native_physics_hash':sha(ROOT/'freeze.json'),'per_scene_sha256':sha(target),'comparisons':output})
    for arm,x in output.items():
        print(arm,x['full']['paired_mean_delta'],x['full']['by_recording']['interval95']['ds'],flush=True)

if __name__=='__main__':
    paired()
