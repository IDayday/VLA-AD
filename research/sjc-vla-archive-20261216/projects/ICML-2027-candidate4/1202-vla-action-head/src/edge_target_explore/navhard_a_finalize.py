"""Add native v2 and Waymo to an actually qualified successor for release role A."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from readout import TASK


BASE=TASK/'runtime/edge-target-explore'
OUT=BASE/'navhard-a-final-admission'
GROUPS={'first':BASE/'navhard-a-eligibility','committee':BASE/'navhard-six-drivor'}


def qualified(group):
    from anchor_explore import digest, read, unchanged, validated_score
    from bc_expand import bind

    scope=GROUPS[group]
    receipt=scope/'accepted.json'
    d=read(receipt)
    name=d['selected_for_A']
    if not name:
        raise ValueError('No tested A candidate passed both part of qualification')
    row=d['candidates'][name]
    if ((d['NAVTEST_rows'],d['NAVTEST_recordings'],d['NavHard_groups'],d['NavHard_scenes'],d['NavHard_recordings'])!=(12146,44,225,5912,34)
             or not row['passes_both'] or row['v1']['value']<94 or row['navhard']['scores']['value']<45):
        raise ValueError('Both A admissions require the same actual frozen deployment candidate')
    if group=='first':
        record=read(scope/'frozen.json')['additional_candidates'][name]
        policy,actor=(TASK/record[k]['path'] for k in ('policy','actor'))
        if any(bind(TASK/record[k]['path'])!=record[k] for k in ('policy','actor')):
            raise ValueError('Confirmed A policy changed')
    else:
        policy=scope/'policies'/f'{name}.json'
        actor=Path(__file__).with_name('navhard_six_drivor_actor.py')
        if name not in read(scope/'source-chosen.json')['target_arms']:
            raise ValueError('New A rule differs from the source-locked committee policy')
    export=read(scope/'TEST/exports.json')
    chosen=export['aliases'][name]
    action=TASK/export['unique'][chosen]['path']
    if (bind(action)!=export['unique'][chosen] or digest(action)!=row['v1']['forecast_sha256'] or
            validated_score(TASK/row['v1']['native_receipt'],chosen,digest(action),'v1')!=row['v1']):
        raise ValueError('The chosen A needs identical real NAVTEST prediction identity in its two native protocols')
    result=OUT/group
    unchanged(result/'frozen.json',{'strategy':name,'recorded_name':chosen,'arm':'navhard-A-'+name,
              'actor':bind(actor),'policy':bind(policy),'prediction':bind(action),'qualification':bind(receipt),
              'existing_v1':row['v1'],'existing_NavHard':row['navhard'],'WOD_used_for_selection':False})
    return result,read(result/'frozen.json')


def evaluate_v2(group):
    from anchor_explore import digest, unchanged, validated_score
    from bc_expand import bind

    out,d=qualified(group)
    forecasts=TASK/d['prediction']['path']
    dest=out/'v2'
    arm=d['strategy']
    if not dest.exists():
        with TemporaryDirectory(dir=out) as tmp:
            draft=Path(tmp)/'v2'
            subprocess.run([sys.executable,'-Bu','src/score_policies.py','--split','TEST','--protocol','v2','--workers','16',
                           '--verify-scenes','16','--predictions',f'{arm}={forecasts}','--output',str(draft)],cwd=TASK,check=True)
            draft.rename(dest)
    score=validated_score(dest/'complete.json',arm,digest(forecasts),'v2')
    unchanged(out/'native-v2-accepted.json',{'same_A_identity':bind(out/'frozen.json'),'v2':score})
    print(score,flush=True)


def evaluate_wod(group):
    out,d=qualified(group)
    name=d['arm']
    shell=['bash',str(TASK/'src/edge_waymo/run_extension.sh')]
    params=['--weights',str(TASK/d['policy']['path']),'--program',str(TASK/d['actor']['path']),
            '--proof',str(out/'frozen.json'),'--weight-sha',d['policy']['sha256']]
    for stage,options in (('freeze',params),('infer',[]),('score',[])):
        subprocess.run([*shell,stage,name,*options],cwd=TASK,check=True)
    print(name,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('group',choices=GROUPS)
    cli.add_argument('kind',choices=('freeze','v2','wod'))
    action=cli.parse_args()
    {'freeze':qualified,'v2':evaluate_v2,'wod':evaluate_wod}[action.kind](action.group)
