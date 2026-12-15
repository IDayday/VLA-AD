"""Freeze the matched offline teacher comparator and run the same native workflows."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import gtrs_teacher_navsafe as runner
from gtrs_drivor_a20_actor import NAME, RULE, load_policy
from gtrs_teacher_adaptive_actor import READOUT
from gtrs_teacher_native import CONFIGS, FORMAL, NAMES
from gtrs_teacher_source import TASK, digest, read, utc, verify, write
from policy import HERE

OUT = FORMAL/'matched-drivor-a20'
NATIVE = OUT/'official/TEST'
PLAN = OUT/'frozen-policy.json'
NAV = TASK/'runtime/edge-external/navsafe/drivor-matched-gtrs-a20'
LOCK = NAV/'actor.json'
SCRIPT = HERE/'gtrs_drivor_a20_navsafe.sh'
PLUGIN=Path(__file__).with_name('gtrs_drivor_a20_actor.py')
PROPOSED = FORMAL/'v2-readout-selection/policies/gtrs-joint-a20/policy.json'
FROZEN_GTRS = TASK/'runtime/edge-external/navsafe/gtrs-final-eligible/B-eligible.json'
ADAPTER = ('gtrs_drivor_a20_eval.py','gtrs_drivor_a20_actor.py','gtrs_drivor_a20_navsafe.sh','gtrs_drivor_a20_scene.py',
           'gtrs_teacher_navsafe.py','local_c4_entry.py','actor_extension.py')


def immutable(path,data):
    if path.exists() and read(path)!=data:
        raise ValueError(f'Different teacher comparison identity {path}')
    if not path.exists():
        write(path,data)


def setup():
    from navsafe_balanced import FORECAST
    from gtrs_teacher_actor import RELEASE

    OUT.mkdir(exist_ok=True)
    NAV.mkdir(exist_ok=True)
    base = FORMAL/'trained/complete.json'
    trained=read(base)
    proofs={arm:base.with_name(arm+'.json') for arm in ('drivor','gtrs')}
    fitted={}
    for arm,p in proofs.items():
        verify(p,trained['arms'][arm])
        fitted[arm]=read(p)
        verify(p.with_name(arm+'.pt'),fitted[arm]['weights'])
    training_identity=('architecture','rows','epochs','initial','seed','target_receipt')
    common={k:fitted['drivor'][k] for k in training_identity}
    if common!={k:fitted['gtrs'][k] for k in training_identity} or common['rows']!=7168:
        raise ValueError('Missing matched training exposure, initialization or target identity')
    gtrs_cfg=read(PROPOSED)
    if (read(FROZEN_GTRS)['arm']!='gtrs-joint-a20' or gtrs_cfg['rule']!=RULE
            or read(FROZEN_GTRS)['thresholds_and_scores']!=RULE
            or gtrs_cfg['original_sha256']!=digest(CONFIGS[NAMES['gtrs']])):
        raise ValueError('The matched DrivoR head must use exactly the evaluated source GTRS')
    control=CONFIGS[NAMES['drivor']]
    if read(control)['weight_sha256']!=fitted['drivor']['weights'] or read(CONFIGS[NAMES['gtrs']])['weight_sha256']!=fitted['gtrs']['weights']:
        raise ValueError('Compared reference models differ from matched source-fit weights')
    refs=[*proofs.values(),*[p.with_suffix('.pt') for p in proofs.values()],base,control,PROPOSED,FROZEN_GTRS,READOUT,PLUGIN,
          CONFIGS[NAMES['gtrs']],HERE/'gtrs_teacher_actor.py',HERE/'gtrs_teacher_adaptive_actor.py']
    cfg={'name':NAME,'rule':RULE,'reference':str(control.relative_to(TASK)),'sources':{str(p.relative_to(TASK)):digest(p) for p in refs},
         'fixed_training':common,'registered_utc':read(PLAN)['registered_utc'] if PLAN.is_file() else utc(),
         'train_comparison':'Same original 5120 NAVTRAIN+2048 SimScale FIT, same .20 recorded+.80 respective offline teacher mixture. Only source teacher trajectory labels differ.'}
    immutable(PLAN,cfg)
    backbone=read(RELEASE/'verification.json')['backbone']['weights_sha256']
    proof=read(FROZEN_GTRS.parent/'actor.json')['backbone_sha256']
    if backbone!=proof:
        raise ValueError('Source evaluation and physical renderer used different G2 weights')
    immutable(LOCK,{'backbone_sha256':backbone,'arms':{NAME:{'plugin':runner.local.reference(PLUGIN),
              'checkpoint':runner.local.reference(PLAN),'dependencies':[runner.local.reference(p) for p in refs]}},
              'registration':'One matched DrivoR control. No new training and no hyperparameter differences.'})
    current=read(FROZEN_GTRS.parent/'freeze.json')
    immutable(NAV/'freeze.json',{**current,'frozen_weights':runner.identities()})
    immutable(NAV/'schedule.json',{**read(FORECAST),'phase_freeze_sha256':digest(NAV/'freeze.json')})


def export():
    setup()
    sys.path[:0]=[str(TASK/'src/edge_proposals'),str(TASK/'src/edge_evening'),str(TASK/'src')]
    from full_eval import external_observation

    torch.set_num_threads(6)
    features,aux,proof=external_observation('sft-g2','TEST')
    actor=load_policy(PLAN)
    tokens=features.tokens.tolist()
    if len(tokens)!=12146:
        raise ValueError('Only original matched physical NAVTEST observations are allowed')
    outputs=[]
    for start in range(0,len(tokens),48):
        ix=np.arange(start,min(start+48,len(tokens)))
        x=features.gather(ix)
        outputs.append(actor(x['z'],x['query'],aux[ix]).numpy())
    trajectories=np.concatenate(outputs)
    NATIVE.mkdir(parents=True,exist_ok=True)
    candidate=NATIVE/(NAME+'.json')
    write(candidate,dict(zip(tokens,trajectories.tolist(),strict=True)))
    alt=FORMAL/'v2-readout-selection/official/TEST'
    existing=alt/'gtrs-joint-a20.json'
    verify(existing,read(alt/'exports.json')['files']['gtrs-joint-a20'])
    expected=read(existing)
    if expected.keys()!=set(tokens):
        raise ValueError('Original GTRS and matched control did not use the same native roster')
    distance=np.linalg.norm(trajectories[...,:2]-np.asarray([expected[t] for t in tokens],dtype=np.float32)[...,:2],axis=-1).max(-1)
    write(NATIVE/'exports.json',{'rows':len(tokens),'bound':digest(PLAN),'files':{NAME:digest(candidate)},
          'aliases':{NAME:NAME},'source_observation':proof,'gtrs_source_forecasts':digest(existing),
          'cases_moving_more_than_10cm':int(np.sum(distance>.10)), 'mean_max_same_input_distance_m':float(distance.mean())})


def score(proto):
    sys.path[:0]=[str(TASK/'src/edge_evening'),str(TASK/'src')]
    import official
    official.ROOT=OUT
    official.score('TEST',proto)


def compare():
    from source_clearance_full_pair import load
    from source_clearance_screen import recording_bootstrap
    original=FORMAL/'v2-readout-selection/official/TEST'
    values={}
    for proto in ('v2','v1'):
        baseline,truth,_=load(original/('native-'+proto),'gtrs-joint-a20')
        actual,control,_=load(NATIVE/('native-'+proto),NAME)
        ids=sorted(truth)
        if truth.keys()!=control.keys():
            raise ValueError('Original GTRS and exact control not evaluated on same 12146')
        if proto=='v2':
            clusters=np.array([truth[t]['log_name'].rsplit('_',2)[0] for t in ids])
        recorded = {}
        for field in ('score','drivable_area_compliance','ego_progress'):
            difference=100*np.array([float(truth[t][field])-float(control[t][field]) for t in ids])
            recorded[field]={'gtrs_minus_drivor':float(difference.mean()),**recording_bootstrap(difference,clusters)}
        values[proto]={'gtrs_score':baseline['value'],'matched_drivor_score':actual['value'],'native_paired_differences':recorded}
    write(NATIVE/'matched-teachers.json',{'original_cases':12146,'control_rule':RULE,'source_training':read(PLAN)['fixed_training'],
          'scores':values,'same_gtrs_native_source':read(FROZEN_GTRS),'control_actor':digest(PLAN)})


def launch(args):
    class Driver:
        STDOUT=subprocess.STDOUT
        @staticmethod
        def run(cmd,**kwargs):
            if Path(cmd[0])!=HERE/'gtrs_teacher_navsafe.sh':
                raise ValueError('Changed real renderer source')
            return subprocess.run([SCRIPT,*cmd[1:]],**kwargs)
    with patch.object(runner,'subprocess',Driver):
        runner.run(args)


if __name__=='__main__':
    op,*args=sys.argv[1:]
    with patch.multiple(runner,ARM=NAME,ARMS=(NAME,),ADAPTER=ADAPTER,NAV=NAV,NATIVE=NAV,LOCK=LOCK):
        if op in ('setup','export','compare'):
            globals()[op]()
        elif op in ('v1','v2'):
            score(op)
        elif op=='actor':
            with patch.multiple(runner.local,LOCK=LOCK,ARMS=(NAME,)):
                runner.local.actor('navsafe',args)
        elif op=='smoke-proof':
            runner.check_smoke()
        else:
            launch([op,*args])
