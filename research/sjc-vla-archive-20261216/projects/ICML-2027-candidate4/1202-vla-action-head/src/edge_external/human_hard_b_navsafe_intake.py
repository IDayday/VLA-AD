"""Run the original physical hard-B NavSafe population on authorized replacement nodes."""

import argparse
import csv
import fcntl
import os
from pathlib import Path
import socket
from unittest.mock import patch

import numpy as np

import human_hard_b_navsafe as hard
from gtrs_teacher_source import digest, read, write


HOME = hard.HOME
ARCHIVE = hard.TASK/'records/dlc-rotation-dec07/admission/hard-b-navsafe'
PARTS = {'gate':'gate-v1','p00':'pooled-00-01-v1','p02':'pooled-02-03-v1','summary':'matched-full-v1'}
DEFAULT = {'gate':hard.SECOND_DLC, **{f'p{i:02}':node for i,node in hard.POOL_NODES.items()}}
FROZEN_FILES = (hard.DSW,hard.READY,hard.LOCK,HOME/'freeze.json',HOME/'schedule.json',hard.QUEUE)


def stage_hashes():
    return {str(path):digest(path) for path in FROZEN_FILES}


def authority(part):
    return ARCHIVE/f'{part}-handoff.json'


def authorized_job(part):
    signed = authority(part)
    return read(signed)['new_job'] if signed.is_file() else DEFAULT[part]


def source(part, job):
    plan = read(authority(part))
    archive = Path(plan['archived_original_task'])
    old = read(archive)
    if (plan['new_job']!=job or old['id']!=hard.PREFIX+PARTS[part]
            or digest(archive)!=plan['original_task_sha256'] or plan['immutable_scientific_inputs']!=stage_hashes()):
        raise ValueError('The transferred physical task differs from its original ownership or frozen inputs')
    if not read(hard.DSW)['same_plan_bitwise']:
        raise ValueError('The same B must have the actual bitwise NavSafe observation and physical callback')
    return plan


def paired_with_a():
    final_a = hard.RUNTIME/'navsafe/human-final-a'
    proof_a = final_a/'matched-full/complete.json'
    proof_b = HOME/'matched-with-b/complete.json'
    roster = read(HOME/'freeze.json')
    rows = {v['token']:v['source_recording'] for v in roster['rows']}
    name_a = hard.base.NAME
    if (read(proof_a)['main']!=name_a or read(proof_b)['main']!=hard.NAME or len(rows)!=280
            or any(read(p)['scenes']!=280 for p in (proof_a,proof_b))):
        raise ValueError('Pair only physically complete same-role case sets')
    inputs = {}
    for root,name in ((HOME,hard.NAME),(final_a,name_a)):
        frozen = {k:v for k,v in read(root/'freeze.json').items() if k!='frozen_weights'}
        if frozen!={k:v for k,v in roster.items() if k!='frozen_weights'}:
            raise ValueError('A and B do not share the complete physical NavSafe configuration')
        inputs[name] = hard.paired.verify_native(root,hard.CASES,(name,))
        if set(inputs[name])!=set(rows):
            raise ValueError('Unexpected native case membership')
    path = HOME/'matched-with-a/paired-scenes.csv'
    path.parent.mkdir(exist_ok=True)
    native = []
    for token, recording in sorted(rows.items()):
        a,b = (inputs[name][token][name] for name in (name_a,hard.NAME))
        if a['observed']['first']!=b['observed']['first']:
            raise ValueError('Initial camera and ego do not match for '+token)
        if a['state']==b['state']=='SCORED':
            native.append((token,recording,a['score'],b['score'],a['reason'],b['reason']))
    with path.with_suffix('.pending').open('w',newline='') as handle:
        out=csv.writer(handle)
        out.writerow(('case','source_recording',name_a,hard.NAME,'A_termination','B_termination'))
        out.writerows(native)
    path.with_suffix('.pending').replace(path)
    delta = np.array([b-a for _,_,a,b,_,_ in native],float)
    stats = hard.paired.recording_bootstrap(delta,np.array([row[1] for row in native])) if len(delta) else {}
    write(path.parent/'complete.json',{'A': name_a,'B':hard.NAME,'native_A':hard.native.local.reference(proof_a),
           'native_B':hard.native.local.reference(proof_b),'official_cases':280,'scored_in_both':len(delta),
           'B_minus_A_DS':float(delta.mean()) if len(delta) else None,'paired':stats,
           'first_physical_observation_matched_for_all':True,'pairs':hard.native.local.reference(path)})


def execute(part,job):
    permitted = {'c4-dec07-navsafe-hard-b-'+part}
    if part=='pair-a' and job==hard.SECOND_DLC:
        permitted.add(hard.PREFIX+'pair-a')
    if (socket.gethostname()!=job+'-master-0' or os.getenv('COMPUTE_POOL_NODE')!=socket.gethostname()
            or os.getenv('COMPUTE_POOL_TASK') not in permitted):
        raise ValueError('Run only on the specifically bound replacement worker')
    if part!='pair-a':
        source(part,job)
    with ((ARCHIVE/f'{part}-physical-write.lock').open('a') as lock):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if part=='pair-a':
            if not (HOME/'matched-with-a/complete.json').is_file():
                paired_with_a()
            return
        native, shared, base, paired = hard.native, hard.shared, hard.base, hard.paired
        effective_pools = {i:authorized_job(f'p{i:02}') for i in hard.POOL_NODES}
        with (patch.multiple(native,ARM=hard.NAME,ARMS=(hard.NAME,),NAV=HOME,NATIVE=HOME,LOCK=hard.LOCK,ADAPTER=hard.ADAPTER),
              patch.multiple(shared,NAME=hard.NAME,HOME=HOME,READY=hard.READY,LOCK=hard.LOCK,QUEUE=hard.QUEUE,
                             SCRIPT=hard.HERE/hard.ADAPTER[2],SECOND_DLC=job,digest=lambda name:digest(Path(name))),
              patch.multiple(base,NAME=hard.NAME,HOME=HOME,READY=hard.READY,TRANSFER=hard.TRANSFER,LOCK=hard.LOCK,
                             DSW=hard.DSW,HUG=hard.HUG,SECOND_DLC=authorized_job('gate'),POOL_NODES=effective_pools),
              patch.multiple(paired,NAME=hard.NAME,HOME=HOME,READY=hard.READY)):
            if part=='gate':
                base.verify_hug()
                base.devices('gate',job)
                shared.launch(['gate',hard.CASES[0],'--arms',hard.NAME])
                base.verify_runtime_placement('gate')
                paired.aggregate('gate')
            elif part=='summary':
                base.verify_runtime_placement('with-b')
                paired.aggregate('with-b')
            else:
                shard=int(part[1:])
                base.devices(part,job)
                shared.launch(['balanced',hard.CASES[shard+1],'--shard',str(shard)])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part',choices=(*PARTS,'pair-a'))
    parser.add_argument('job')
    args=parser.parse_args()
    execute(args.part,args.job)
