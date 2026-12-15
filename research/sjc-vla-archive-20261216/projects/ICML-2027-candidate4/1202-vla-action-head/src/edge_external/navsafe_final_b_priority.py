"""Keep remaining original GTRS groups on B and let the final delivery B's fixed 16 run first."""

import os
from pathlib import Path
from time import sleep

from gtrs_teacher_source import TASK, digest, read, utc, write
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from submit_campaign import SECOND_DLC, submit

ROOT=TASK/'runtime/edge-external/navsafe'
CONTROL=ROOT/'gtrs-final-eligible/cross-node-16-prefix'
CROSS=CONTROL/'passed.json'
RELEASE=CONTROL/'after-delivery-b-priority.json'
ENDING=ROOT/'bc-final-b'
ARCHIVE=SPECS.parent/'edge-external-final-b-priority-cross-node-v1'
GTRS02='c4-e4-navsafe-gtrs-final-eligible-balanced-02-v1'
GTRS03='c4-e4-navsafe-gtrs-final-eligible-balanced-03-v1'
BC='c4-e4-navsafe-bc-final-b-gate-v1'
PROOF_TASK='c4-e4-navsafe-gtrs-cross-node-16-prefix-v1'
GTRS_OLD_FULL='c4-e4-navsafe-gtrs-final-eligible-matched-full-v1'


def job(data):
    pos=data['argv'].index('--job')
    return data['argv'][pos+1]


def adapt(task, data, requirements):
    base=str(TASK.parents[1])
    specs=[Path(p.replace('{workspace}',base)) for p in data['code_files'] if '/src/edge_external/' in p]
    for source in specs:
        frozen=str(source).replace(base,'{workspace}',1)
        if digest(source)!=data['code_files'][frozen]:
            raise ValueError(f'The unchanged physical source changed since signing: {source}')
    command=[item.replace('{workspace}',base) for item in data['argv'][data['argv'].index('--')+1:]]
    original_gates=[Path(p) for p in data['required_paths'] if Path(p).is_relative_to(TASK)]
    if task==BC:
        dependencies=[i for i in data['after'] if i!=GTRS_OLD_FULL]
        dependencies.append(PROOF_TASK)
        priority=-13
    else:
        dependencies=[*data['after'],PROOF_TASK]
        priority=data['priority']
    submit(task,command,specs,gpus=16,priority=priority,job=SECOND_DLC,
           deps=dependencies,gates=[*original_gates,*requirements])


def run():
    qc=read(CROSS)
    if (qc['status']!='EXACT_GTRS_CAMERA_ACTIONS_AND_NATIVE_LQR_BOTH_ACTUAL_NODES'
            or len(qc['prefix_repeats'])!=16 or qc['locked_actor']!=digest(CONTROL.parent/'actor.json')
            or qc['locked_physics']!=digest(CONTROL.parent/'freeze.json')):
        raise ValueError('Keep the already-running native tasks in case cross-node verification differs')
    if job(read(task_file(GTRS03)))!=SECOND_DLC:
        raise ValueError('The already-prioritized third GTRS group should have its valid second-node signoff')
    targeted={}
    for task in (BC,GTRS02):
        spec=read(task_file(task))
        if unclaimed(task):
            if spec['resources']['gpus']!=16 or (task==GTRS02 and job(spec)==SECOND_DLC):
                raise ValueError('Expected the original scoped group before changing priority')
            targeted[task]=spec
    if not targeted or RELEASE.is_file():
        return
    ARCHIVE.mkdir(exist_ok=False)
    src={k:digest(task_file(k)) for k in targeted}
    archived=[]
    published=[]
    try:
        for task in targeted:
            original=task_file(task)
            if not unclaimed(task) or digest(original)!=src[task] or digest(SPECS/original.name)!=src[task]:
                raise ValueError('A requested original physical job became claimed or changed')
            original.rename(ARCHIVE/original.name)
            archived.append(task)
        sleep(8)
        if not all(unclaimed(i) for i in targeted):
            raise ValueError('A worker had already claimed an original snapshot; preserve the real allocation')
        for task,spec in targeted.items():
            adapt(task,spec,[RELEASE,CROSS])
            published.append(task)
        receipt={'status':'ONLY_UNCLAIMED_PHYSICAL_SCENE_GROUPS_REBOUND_AND_ONE_FIXED_GATE_PROMOTED',
                 'old_specs_sha256':src,'new_specs_sha256':{k:digest(task_file(k)) for k in published},
                 'same_tail_proof_sha256':digest(CROSS),'other_gtrs_node_already_signed':SECOND_DLC,
                 'prior_gtrs_01_remains_unchanged':'c4-e4-navsafe-gtrs-final-eligible-balanced-01-v1',
                 'plan':'Delivery BC 16 at -13, GTRS 02/03 at -12, remaining delivery BC at -11. Claimed runs remain undisturbed.',
                 'utc':utc()}
        write(ARCHIVE/'receipt.json',receipt)
        write(RELEASE,receipt)
        queue=ENDING/'queue.json'
        old=read(queue)
        if BC in published:
            old['tasks'][BC]=digest(task_file(BC))
            old['scope']='The fixed latest-B 16 scene gate may use the next slot after old stage B and actual cross-node proof. The two still-unclaimed GTRS 66s retain higher priority than the latest-B 264 remainder.'
            old['reprioritization']=digest(RELEASE)
            write(queue,old)
    except BaseException:
        if RELEASE.is_file():
            raise
        for key in reversed(published):
            live=task_file(key)
            if not unclaimed(key):
                raise ValueError('Unexpected claim despite missing required dispatch receipt; preserve active jobs')
            if live.exists():
                live.rename(ARCHIVE/f'{key}.interrupted.json')
        for key in archived:
            filename=task_file(key)
            if not filename.exists():
                copy_exact(ARCHIVE/filename.name,filename)
                copy_exact(ARCHIVE/filename.name,SPECS/filename.name)
        raise


if __name__=='__main__':
    run()
