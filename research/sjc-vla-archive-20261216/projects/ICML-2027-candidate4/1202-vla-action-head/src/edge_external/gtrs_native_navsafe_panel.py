"""Run the released GTRS actor on the original 16 fixed physical gate scenes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import math
import os
from pathlib import Path
import socket
import subprocess

import numpy as np

from gtrs_native_navsafe_verify import HOME, HERE, REFERENCE, SCENE, compare
from gtrs_teacher_source import TASK, digest, read, utc, verify as check_hash, write
from navsafe_expert_comparison import EXPERT_NAMES, ROOT, verify
from navsafe_hard_reference import OLD_NAMES
from submit_campaign import BASELINE, SECOND_DLC, submit

SIM=HOME/'fixed-16-native'
LOCK=HOME/'fixed-16-bound.json'
ENG=HOME/'dsw-same-native-v1/engineering-accepted.json'
GTRS_STUDENT=ROOT/'gtrs-final-eligible'
GPU='c4-e4-navsafe-native-gtrs-teacher-fixed16'
CPU='c4-e4-navsafe-native-gtrs-teacher-fixed16-paired'
AFTER='c4-e4-navsafe-bc-final-b-matched-full-v1'
TEACHER='gtrs-dense-vov-sim-expert-navhard'
STUDENT='gtrs-joint-a20'
AGGREGATE=HOME/'matched-fixed16'


def freeze():
    registered=read(ROOT/'freeze.json')
    panel=registered['gate_tokens']
    bridged=read(ENG)
    if (len(panel)!=16 or len(set(panel))!=16 or SCENE not in panel or bridged['genuine_replans']!=7
            or bridged['native_control_calls_after_handoff']!=22 or bridged['vla_used']):
        raise ValueError('The named public GTRS actor requires its accepted original input and control gate')
    signature={'scope':'preexisting 16 real physical engineering cohort, not a 280 estimate',
               'scene_ids':panel,'original_shared_assets':digest(ROOT/'freeze.json'),
               'same_author_weights_and_dsw':digest(ENG),'author_scene_launch':digest(HERE/'gtrs_native_navsafe.sh'),
               'author_scene_program':digest(HERE/'gtrs_native_navsafe_scene.py'),
               'current_B_same_frame_baseline':digest(REFERENCE/'matched-gate/complete.json'),
               'current_GTRS_student_matched_panel':digest(GTRS_STUDENT/'matched-gate/complete.json'),
               'reuse_sentence':'Use only actual author top-1 and independent LQR. Unscorable native outcomes are retained explicitly.',
               'execute_after_existing_B_full':AFTER,'node':SECOND_DLC}
    if LOCK.exists() and read(LOCK)!=signature:
        raise ValueError('Existing author GTRS panel changed after registration')
    if not LOCK.exists():
        write(LOCK,signature)
    return signature


def task(item):
    token,device=item
    folder=SIM/token
    folder.mkdir(exist_ok=True,parents=True)
    marker=folder/'accepted.json'
    certificate=digest(LOCK)
    if marker.is_file():
        accepted=read(marker)
        if accepted['panel']!=certificate or accepted['scene']!=token:
            raise ValueError('Previously accepted physical author episode changed identity')
        dest=Path(accepted['attempt'])
        check_hash(dest/'plan_records.json',accepted['native_exposure']['paired_pose_plan_sha256'])
        check_hash(dest/'policy.jsonl',accepted['native_exposure']['native_3camera_trace_sha256'])
        if accepted['score'] is not None:
            check_hash(dest/'navsafe_metrics.json',accepted['native_score_sha256'])
        return marker
    attempt=folder/f'attempt-{len(list(folder.glob("attempt-*"))):02}'
    attempt.mkdir()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,NAVSAFE_PPU_SCENE=token,
             EDGE_NAVSAFE_ENGINEERING='0',EDGE_NAVSAFE_CACHE=str(folder/'cache'))
    with (attempt/'run.log').open('x') as log:
        subprocess.run([HERE/'gtrs_native_navsafe.sh',token,attempt,TEACHER,'--frames','1200'],
                       env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=5400)
    physical=compare(attempt,token=token,device=device,engineering=False)
    native_path=attempt/'navsafe_metrics.json'
    official=read(native_path)
    if official['scenario']['token']!=token:
        raise ValueError('Incorrect native score association')
    score=None
    success=None
    if official['status']=='scored':
        score=official['metrics']['driving_score']
        success=official['metrics']['success']
        if not math.isfinite(score) or not 0<=score<=100:
            raise ValueError('Invalid driving score')
    elif official['termination']['reason']=='infra_failure' or official['status'] not in ('excluded','unscorable'):
        raise ValueError('The author episode ended without a valid native outcome')
    write(marker,{'scene':token,'panel':certificate,'native_exposure':physical,'attempt':str(attempt),
          'native_score_sha256':digest(native_path),'state':official['status'],'score':score,
          'success':success,'termination':official['termination']['reason'],'native_frame_count':official['frames']['total']})
    print(token,score,official['termination']['reason'],flush=True)
    return marker


def launch():
    proof=freeze()
    if (socket.gethostname()!=SECOND_DLC+'-master-0' or not os.environ.get('COMPUTE_POOL_TASK')):
        raise ValueError('The actual study uses the original authorized NavSafe node only')
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:
        raise ValueError('The fixed-16 study requires 16 distinct actual PPUs')
    check_hash(ROOT/'freeze.json',proof['original_shared_assets'])
    check_hash(ENG,proof['same_author_weights_and_dsw'])
    with ThreadPoolExecutor(16) as workers:
        completed=list(workers.map(task,zip(proof['scene_ids'],devices,strict=True)))
    write(SIM/'accepted.json',{'physical_ppus':devices,'members':{p.parent.name:digest(p) for p in completed},
          'current_panel':digest(LOCK),'node':SECOND_DLC,'accepted_utc':utc()})


def reduce():
    panel=freeze()
    receipts=read(SIM/'accepted.json')
    if receipts['current_panel']!=digest(LOCK) or set(receipts['members'])!=set(panel['scene_ids']):
        raise ValueError('Unverified or changed full original fixed-16 author panel')
    refs={
        STUDENT:verify(GTRS_STUDENT,('paired-gate-v1',),(STUDENT,)),
        'winner':verify(ROOT,OLD_NAMES[:1],BASELINE),
        'expert':verify(ROOT,EXPERT_NAMES[:1],('expert',)),
    }
    if any(set(r)!=set(panel['scene_ids']) for r in refs.values()):
        raise ValueError('The controls must use the identical 16 observed native cases')
    actual=[]
    for token,stamp in receipts['members'].items():
        p=SIM/token/'accepted.json'
        check_hash(p,stamp)
        x=read(p)
        source=Path(x['attempt'])
        check_hash(source/'navsafe_metrics.json',x['native_score_sha256'])
        old=refs[STUDENT][token][STUDENT]
        controls={key:group[token][key] for key,group in refs.items()}
        if any(row['observed']['first']!=old['observed']['first'] for row in controls.values()):
            raise ValueError('An existing matched comparison changed original input fingerprints')
        inputs=old['observed']['first']
        native=x['native_exposure']['matched_velocity_position_and_transformed_command']
        if len(inputs)!=3 or set(native)!={'0','5','8'}:
            raise ValueError('The native GTRS comparison is missing a physical first-input frame')
        actual.append((token,x,controls))
    AGGREGATE.mkdir(exist_ok=True,parents=True)
    case_csv=AGGREGATE/'paired-scenes.csv'
    with case_csv.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scene','native_teacher','teacher_state','teacher_termination','teacher_native_frames',*refs])
        for token,row,controls in actual:
            w.writerow([token,row['score'],row['state'],row['termination'],row['native_frame_count'],*[controls[k]['score'] for k in refs]])
    outcomes={}
    for model in refs:
        rows=[(result['score'],others[model]['score']) for _,result,others in actual
              if result['score'] is not None and others[model]['score'] is not None]
        if rows:
            values=np.asarray(rows)
            d=values[:,0]-values[:,1]
            outcomes[model]={'same_scorable_case_count':len(values),'author_ds':float(values[:,0].mean()),
                'reference_ds':float(values[:,1].mean()),'author_minus_reference':float(d.mean()),
                'wins_losses_ties':[int((d>0).sum()),int((d<0).sum()),int((d==0).sum())]}
        else:
            outcomes[model]={'same_scorable_case_count':0}
    own=[row['score'] for _,row,_ in actual if row['score'] is not None]
    write(AGGREGATE/'complete.json',{'scope':'pre-existing fixed 16 real cases, optional mentoring comparison',
         'native_control_and_source_frozen':digest(LOCK),'all_native_episode_outputs':digest(SIM/'accepted.json'),
         'teacher_is_non_vla':True,'physical_episode_outcomes':len(actual),
         'scored':len(own),'native_ds_on_scorable_panel':float(np.mean(own)) if own else None,
         'successes':sum(row['success'] is True for _,row,_ in actual),
         'terminal_reasons':dict(Counter(row['termination'] for _,row,_ in actual)),
         'pairwise':outcomes,'scene_csv_sha256':digest(case_csv)})
    print(len(actual),len(own),outcomes,flush=True)


def register():
    freeze()
    files=[HERE/name for name in ('gtrs_native_navsafe_panel.py','gtrs_native_navsafe_verify.py',
             'gtrs_native_navsafe_scene.py','gtrs_native_navsafe.sh','navsafe_scene.py',
             'navsafe_expert_comparison.py','navsafe_hard_reference.py','gtrs_teacher_source.py')]
    command=['{python}','-B','src/edge_external/gtrs_native_navsafe_panel.py']
    specifications=TASK/'records/edge-cluster/tasks'
    if not (specifications/f'{GPU}.json').exists():
        submit(GPU,[*command,'launch'],files,gpus=16,priority=2,job=SECOND_DLC,
               deps=[AFTER],gates=[LOCK,ENG,REFERENCE/'matched-full/complete.json'])
    if not (specifications/f'{CPU}.json').exists():
        submit(CPU,[*command,'reduce'],files,gpus=0,priority=2,job=SECOND_DLC,
               deps=[GPU],gates=[LOCK,SIM/'accepted.json'])
    write(HOME/'registered.json',{'tasks':{k:digest(specifications/f'{k}.json') for k in (GPU,CPU)},
         'after':AFTER,'actual_node':SECOND_DLC,'scope':'Separate lower-priority optional non-VLA fixed16; no 280 requested.'})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('register','launch','reduce'))
    {'register':register,'launch':launch,'reduce':reduce}[cli.parse_args().action]()
