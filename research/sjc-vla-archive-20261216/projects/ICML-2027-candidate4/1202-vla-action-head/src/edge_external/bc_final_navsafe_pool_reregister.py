"""Recover both delivery-B pools before any native result could be overwritten."""

from pathlib import Path
import shutil

import bc_final_navsafe as delivery
from gtrs_teacher_source import TASK,digest,read,utc,verify,write
from promote_navsafe_balanced import POOL,SPECS,copy_exact,task_file,unclaimed
from submit_campaign import SECOND_DLC,submit

PREFIX='c4-e4-navsafe-bc-final-b-'
POOLS=(PREFIX+'pooled-00-01-v1',PREFIX+'pooled-02-03-v1')
AGGREGATE=PREFIX+'matched-full-v1'
ARCHIVE=SPECS.parent/'edge-external-bc-final-b-first-dispatch-recovery-v2'
ACTIVATE=ARCHIVE/'receipt.json'
RUN=TASK/'src/edge_external/bc_final_navsafe_pool_recovery.py'


def specification(spec):
    files=[]
    for value,sha in spec['code_files'].items():
        file=Path(value.replace('{workspace}',str(TASK.parents[1]),1))
        verify(file,sha)
        if file.name!='node.py':
            files.append(file)
    gates=[Path(p) for p in spec['required_paths'] if Path(p).is_relative_to(TASK)]
    args=[s.replace('{workspace}',str(TASK.parents[1]),1) for s in spec['argv'][spec['argv'].index('--')+1:]]
    return files,gates,args


def recover():
    if ACTIVATE.exists():
        return
    if not unclaimed(AGGREGATE):
        raise ValueError('Existing aggregate must remain untouched while claimed')
    stage=read(delivery.QUEUE)
    lock=read(delivery.HOME/'freeze.json')
    if len(set(stage['pairs']['0']['order']+stage['pairs']['2']['order']))!=264:
        raise ValueError('Original twenty-plus groups lost physical cases')
    for path,sha in lock['sources_sha256'].items():
        verify(Path(path),sha)
    if digest(delivery.HOME/'schedule.json')!=stage['original_schedule'] or digest(delivery.HOME/'freeze.json')!=stage['primary_freeze']:
        raise ValueError('Original physical manifest or actor changed')
    archive=[]
    for old in POOLS:
        log=POOL/'claims'/old/'output.log'
        result=POOL/'results'/f'{old}.json'
        exit_record=read(result)
        if exit_record['status']!='FAILED' or "'str' object has no attribute 'open'" not in log.read_text():
            raise ValueError('This recovery is only for the first-run argument type failure')
        archive.append((old,result,log))
    previous=task_file(AGGREGATE)
    old_hash=digest(previous)
    verify(SPECS/previous.name,old_hash)
    state=read(delivery.HOME/'queue.json')
    ARCHIVE.mkdir(exist_ok=False)
    staged=[]
    try:
        for old,result,log in archive:
            block=ARCHIVE/old
            block.mkdir()
            for x,name in ((task_file(old),'definition.json'),(result,'result.json'),(log,'output.log')):
                shutil.copy2(x,block/name)
        previous.rename(ARCHIVE/previous.name)
        sources={old:read(task_file(old)) for old in POOLS}
        original=read(ARCHIVE/previous.name)
        for old,data in sources.items():
            replacement=old.replace('-v1','-path-recovery-v2')
            code,gates,command=specification(data)
            command[2]=str(RUN.relative_to(TASK))
            submit(replacement,command,[*code,RUN],gpus=16,priority=data['priority'],job=SECOND_DLC,
                   deps=data['after'],gates=[*gates,ACTIVATE])
            staged.append(replacement)
        code,gates,command=specification(original)
        submit(AGGREGATE,command,code,gpus=0,priority=original['priority'],job=SECOND_DLC,
               deps=staged,gates=[*gates,ACTIVATE])
        staged.append(AGGREGATE)
        write(ACTIVATE,{'utc':utc(),'reason':'Manifest paths were JSON strings; normalize to pathlib.Path before checking every unchanged hash.',
             'previous_unclaimed_cpu_aggregate_sha256':old_hash,'replacements':{x:digest(task_file(x)) for x in staged},
             'original_physical_and_model_design':digest(delivery.HOME/'freeze.json'),'membership_and_original_schedule':digest(delivery.QUEUE),
             'completed_gate_kept':digest(delivery.HOME/'matched-gate/complete.json'),'node':SECOND_DLC,
             'scientific_arms_and_allocator':'unchanged single stream shared 132 case pools with the same four 66-case receipts'})
        for old in (*POOLS,AGGREGATE):
            state['tasks'].pop(old,None)
        for new in staged:
            state['tasks'][new]=digest(task_file(new))
        write(delivery.HOME/'queue.json',{**state,'path_type_recovery':digest(ACTIVATE)})
    except BaseException:
        if ACTIVATE.exists():
            raise
        for item in reversed(staged):
            if not unclaimed(item):
                raise ValueError('An unactivated task was unexpectedly taken')
            path=task_file(item)
            if path.exists():
                path.rename(ARCHIVE/f'{item}-aborted.json')
        snapshot=ARCHIVE/previous.name
        if snapshot.exists() and not previous.exists():
            copy_exact(snapshot,previous)
            copy_exact(snapshot,SPECS/snapshot.name)
        raise


if __name__=='__main__':
    recover()
