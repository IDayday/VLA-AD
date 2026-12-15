"""Run the two identical-budget source-teacher students on the same actual HUGSIM panel."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import PACKAGE, TASK, digest, read, unchanged, validated_score
from bc_expand import array, bind
from hug_panel import CONTROLLER, HOME
from hug_panel_replication import paired
from hug_readout import module
from hug_search import NODE, RUNTIME, episode


ROOT = TASK/'runtime/edge-target-explore/source-teacher-hug'
SOURCE = TASK/'runtime/edge-external/gtrs-teacher/matched-students'
PLAN = TASK/'research/edge-source-teacher-hug-panel.md'
ACTOR = TASK/'src/edge_external/gtrs_teacher_actor.py'
NAV = SOURCE/'official/TEST'
MAIN = 'source-reference-g2-ungated'
MATCH = 'source-reference-drivor-ungated'
BC = 'anchor-bc-mean-joint-a33'
ARMS = {MAIN:'g2', MATCH:'drivor'}
GROUP = 'c4-vla1202-source-teacher-hug'
PREFIX = 'c4-e4-source-teacher-hug-'
PANEL = ROOT/'panel-accepted.json'


def register():
    roster_path = SOURCE/'training-roster.json'
    roster = read(roster_path)
    labels = read(SOURCE/'targets.json')
    all_rows = [row for key in ('real','moved') for row in roster[key]]
    ids = {r['token'] for r in all_rows}
    all_observations = {(r['raw_path'],r['frame_index']) for r in all_rows}
    ordinary = {Path(r['raw_path']).stem.rsplit('_',2)[0] for r in roster['real']}
    shifted = {Path(r['raw_path']).stem.rsplit('-',2)[0].rsplit('_',2)[0] for r in roster['moved']}
    navsafe = read(TASK/'runtime/edge-external/navsafe/freeze.json')['rows']
    held_logs = set(array('TEST','session').astype(str)) | {r['source_recording'] for r in navsafe}
    held_tokens = set(array('TEST','token').astype(str)) | {r['token'] for r in navsafe}
    if ((len(roster['real']),len(roster['moved']),len(ids),len(all_observations),labels['exposure']) != (5120,2048,7168,7168,7168)
            or roster['split']!='TRAIN' or ids & held_tokens or (ordinary | shifted) & held_logs
            or labels['roster']!=digest(roster_path) or labels['targets']!=digest(SOURCE/'targets.npz')):
        raise ValueError('Changed matched source labels, duplicate observation or evaluation-recording overlap')
    fitted = [read(SOURCE/'trained'/f'{tag}.json') for tag in ARMS.values()]
    for key in ('architecture','epochs','initial','rows','seed','target_receipt'):
        if fitted[0][key]!=fitted[1][key]:
            raise ValueError(f'Unequal matched student training on {key}')
    out = {'plan':bind(PLAN),'roster':bind(roster_path),'targets':bind(SOURCE/'targets.json'),
           'counts':{'real':5120,'moved':2048,'unique_tokens':len(ids),'unique_raw_frame_identities':len(all_observations),
                     'clean_recordings':len(ordinary),'offset_parent_recordings':len(shifted),
                     'unique_recordings':len(ordinary|shifted),'held_token_overlap':0,'held_recording_overlap':0},
           'common_fit':{k:fitted[0][k] for k in ('architecture','epochs','initial','rows','seed','target_receipt')},
           'only_potential_full':MAIN,'gate':'same 32 HD >= .45 or matched gain over BC >= .01'}
    unchanged(ROOT/'source-signed.json',out)
    return out


def model(name):
    if name not in ARMS:
        raise ValueError('Expected one of the two matched source-reference students')
    directory = SOURCE/'policies'/name
    policy = directory/'policy.json'
    original = {'kind':'custom','method':name,'weights':str(policy),'weights_sha256':digest(policy),
                'plugin':str(ACTOR),'plugin_sha256':digest(ACTOR)}
    if name == MAIN:
        verify = read(directory/'source-control-b.json')
        entry = directory/'hug-entry.json'
        if read(entry) != original or verify['same_hug_entry_sha256'] != digest(entry) or verify['scenes']!=12146 or verify['score_v2']<92:
            raise ValueError('Require the previously evaluated G2 student eligible B exact identity')
    config = read(policy)
    if config['rule'] != {'direct_weight':1/3,'epsilon':.008,'support_gate':False}:
        raise ValueError('The teacher match must preserve the exact ungated readout')
    unchanged(HOME/name/'hug-entry.json',original)
    return name,policy


def verify():
    register()
    torch.set_num_threads(1)
    fixture = PACKAGE/'example-features.npz'
    with np.load(fixture,allow_pickle=False) as asset:
        tokens = asset['tokens'].astype(str)
        inputs = [torch.from_numpy(asset[k]) for k in ('z','query','aux')]
    for name in ARMS:
        _, policy = model(name)
        target = NAV/(name+'.json')
        receipt = {p:validated_score(NAV/f'native-{p}'/'complete.json',name,digest(target),p) for p in ('v1','v2')}
        actual = module('current_matched_reference',ACTOR).load_policy(policy)(*inputs).numpy()
        direct = read(target)
        expected = np.asarray([direct[t] for t in tokens],dtype=np.float32)
        error = float(np.max(np.abs(actual-expected)))
        if error>1e-5 or actual.shape!=(8,8,3):
            raise ValueError('Online source-teacher readout must reproduce each actual held feature')
        pilot = {'checkpoint':digest(policy),'actor':digest(ACTOR),'fixture':bind(fixture),'rows':len(tokens),'max_parity_error':error,
                 'NAVTEST':receipt,'source':bind(ROOT/'source-signed.json'),'same_forecast':bind(target)}
        unchanged(ROOT/'hug-proofs'/(name+'.json'),pilot)
        print(name,error,{p:x['value'] for p,x in receipt.items()},flush=True)


def launch(name, stage):
    with (patch.object(anchor_hug,'ROOT',ROOT), patch.object(anchor_hug,'model',model),
          patch.object(anchor_hug,'ACTOR',ACTOR), patch.object(anchor_hug,'SELECTION',PANEL)):
        anchor_hug.launch(name,stage)


def submit(name,stage):
    task = PREFIX+stage+'-'+ARMS[name]
    stamp = TASK/'records/edge-cluster/tasks'/(task+'.json')
    if stamp.is_file():
        return
    cmd = [sys.executable,'-B','src/edge_cluster/submit.py',task,'--group',GROUP,'--job',NODE,
           '--gpus','16','--cpus','80','--mem-gb','345','--priority','-10']
    codes=[Path(__file__),ACTOR,TASK/'src/edge_target_explore/anchor_hug.py',TASK/'src/edge_hugsim/actor.py',PLAN]
    for file in codes:cmd.extend(('--code',str(file.relative_to(TASK))))
    after='c4-e4-bc-less-pull-hug-panel-pair' if stage=='gate' else PREFIX+'pair-gate'
    cmd.extend(('--after',after))
    for file in (ROOT/'hug-proofs'/(name+'.json'),RUNTIME/name/'smoke/complete.json'):
        cmd.extend(('--require-input',str(file.relative_to(TASK))))
    if stage=='full':
        cmd.extend(('--require-input',str(PANEL.relative_to(TASK))))
    subprocess.run([*cmd,'--','{python}','-Bu',str(Path(__file__).relative_to(TASK)),stage,'--name',name],check=True,cwd=TASK)


def submit_pair(stage):
    task = PREFIX+'pair-'+stage
    if (TASK/'records/edge-cluster/tasks'/(task+'.json')).is_file():
        return
    args = [sys.executable,'-B','src/edge_cluster/submit.py',task,'--group',GROUP,'--gpus','0',
            '--cpus','8','--mem-gb','22','--priority','-31','--code',str(Path(__file__).relative_to(TASK)),
            '--code',str(PLAN.relative_to(TASK))]
    for arm in (ARMS if stage=='gate' else (MAIN,)):
        args.extend(('--after',PREFIX+stage+'-'+ARMS[arm]))
    subprocess.run([*args,'--','{python}','-Bu',str(Path(__file__).relative_to(TASK)),'pair-'+stage],check=True,cwd=TASK)


def compare(stage):
    fixed = anchor_hug.roster()
    rows = fixed if stage=='gate' else read(Path(anchor_hug.hug.simulator_run.POPULATION))
    keys = [item['scenario_id'] for item in rows]
    profiles = {MAIN:stage,BC:stage,'expert':'full'}
    if stage=='gate':
        profiles[MATCH]='gate'
    values, receipts = {}, {}
    for name,profile in profiles.items():
        directory=RUNTIME/name/profile
        scope=directory/'complete.json'
        realized=read(scope)
        expected=32 if profile=='gate' else 436
        if (realized['scenes'],realized['controller'])!=(expected,CONTROLLER):
            raise ValueError('Incomplete original matched HUGSIM physical rollout')
        values[name]=dict(episode(directory/'episodes'/name/key/'accepted.json') for key in keys)
        receipts[name]=bind(scope)
    group=defaultdict(list)
    for row in rows:group[row['dataset']].append(row['scenario_id'])
    if stage=='full':
        earlier={r['scenario_id'] for r in fixed}
        group['earlier_panel_32_independently_replayed']=sorted(earlier)
        group['outside_panel_404']=[k for k in keys if k not in earlier]
    def summary(ids):
        return {'means':{k:{metric:float(np.mean([records[t]['metrics'][metric] for t in ids])) for metric in ('hdscore','rc','pdms')}
                         for k,records in values.items()},
                'g2_student_minus':{k:paired(values,MAIN,k,ids) for k in values if k!=MAIN}}
    outcomes={'controller':CONTROLLER,'scenes':len(rows),'native':receipts,'whole':summary(keys),
              'strata':{k:summary(ids) for k,ids in group.items()},'scope':stage,'study':bind(ROOT/'source-signed.json')}
    if stage=='gate':
        mean=outcomes['whole']['means'][MAIN]['hdscore']
        delta=outcomes['whole']['g2_student_minus'][BC]['difference']
        eligible=mean>=.45 or delta>=.01
        outcomes['full_nomination']=MAIN if eligible else None
        unchanged(PANEL,outcomes)
        if eligible:
            submit(MAIN,'full')
            submit_pair('full')
    else:
        unchanged(ROOT/'full-accepted.json',outcomes)
    print(outcomes['whole'],outcomes.get('full_nomination'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('verify','smoke','gate','full','submit','pair-gate','pair-full'))
    p.add_argument('--name',choices=ARMS)
    opt=p.parse_args()
    if opt.action=='verify':
        verify()
    elif opt.action=='submit':
        for arm in ARMS:
            submit(arm,'gate')
        submit_pair('gate')
    elif opt.action.startswith('pair-'):
        compare(opt.action.split('-',1)[1])
    else:
        launch(opt.name,opt.action)
