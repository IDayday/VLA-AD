"""Preserve command exports and reroute only unsigned/failed source label dispatches."""

from pathlib import Path
import json
import subprocess
import sys
from time import sleep

from gtrs_teacher_source import TASK,digest,read,utc,write
from promote_navsafe_balanced import SPECS,POOL,copy_exact,task_file,unclaimed
from offset_native_expanded_submit import BASE,ROOT,SCRIPT,CODE,EXE,definitions

ARCHIVE=TASK/'records/edge-cluster/edge-external-offset-expanded-source-index-recovery'
PATH='src/edge_external/offset_native_expanded_score_runner.py'
ACTIVE=ROOT/'queue-active-source-index-v2.json'


def main():
    archive=ARCHIVE
    archive.mkdir(exist_ok=False)
    source=read(ROOT/'queued.json')['tasks']
    states={}
    failed={}
    for key in definitions():
        if key.endswith('-export') or key=='freeze-roster':
            continue
        name=BASE+key
        state=POOL/'results'/f'{name}.json'
        live=task_file(name)
        if not live.is_file() or digest(live)!=digest(SPECS/live.name):
            raise ValueError(f'Unexpected authority from raw CPU task {name}')
        if state.is_file():
            result=read(state)
            if result['status']!='FAILED' or not key.endswith('-early-true'):
                raise ValueError(f'This recovery must never replace a started or scientifically accepted task: {name}')
            failed[key]=name+'-v2'
            states[key]={'original':name,'failed_result':str(state),'sha256':digest(live)}
        elif not unclaimed(name):
            raise ValueError(f'This source task is already physically claimed: {name}')
        else:
            states[key]={'original':name,'sha256':digest(live)}
    for key,body in states.items():
        p=task_file(body['original'])
        old=archive/p.name
        if key in failed:
            copy_exact(p,old)
        elif unclaimed(body['original']):
            p.rename(old)
        else:
            raise ValueError(f'Source task unexpectedly reached physical claim: {p}')
    sleep(5)
    if any(not unclaimed(state['original']) for name,state in states.items() if name not in failed):
        raise ValueError('Race detecting an already assigned definition; inspect before any duplicate dispatch')
    active={k:v for k,v in source.items() if all(k!=x['original'] for x in states.values())}
    for name,(cpus,mem,priority,deps,required,call) in definitions().items():
        if name not in states:
            continue
        ident=failed.get(name,BASE+name)
        argv=[sys.executable,'-B','src/edge_cluster/submit.py',ident,'--gpus','0','--cpus',str(cpus),'--mem',str(mem),'--priority',str(priority)]
        for x in deps:
            argv+=['--after',failed.get(x,BASE+x)]
        for x in (*required,ACTIVE):
            argv+=['--require-input',str(x)]
        for code in (*CODE,PATH,'src/edge_external/offset_native_expanded_recover.py'):
            argv+=['--code',code]
        argv+=['--','env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1',
               EXE,'-Bu',PATH if call[0]=='score' else SCRIPT,*call]
        doc=json.loads(subprocess.check_output(argv,text=True))
        active[doc['id']]={'after':doc['after'],'resources':doc['resources'],'priority':doc['priority']}
    write(archive/'receipt.json',{'utc':utc(),'preserved_complete_forecasts_and_roster':True,
         'dropped_undefined_worker_index_failure':'Provide source_index using the verified existing actual observation token mapping.',
         'prior_signatures':states,'replacement_for_failed':failed,'scientific_inputs_and_settings_unchanged':True})
    write(ACTIVE,{'tasks':active,'previous_queued':str(ROOT/'queued.json'),'score_dispatch_recovery':str(archive/'receipt.json')})
    print(list(active),flush=True)


if __name__=='__main__':
    main()
