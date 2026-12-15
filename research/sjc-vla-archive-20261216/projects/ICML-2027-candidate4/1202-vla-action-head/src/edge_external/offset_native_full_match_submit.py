"""Append low-priority CPU-only wrong-parent continuations to the frozen source data plan."""

import json
from pathlib import Path
import subprocess
import sys

from offset_native_expanded_submit import BASE,ROOT,CODE,EXE


def main():
    signed=ROOT/'queue-active-source-index-v2.json'
    authority=json.loads(signed.read_text())['tasks']
    runner='src/edge_external/offset_native_expanded_score_runner.py'
    complete='src/edge_external/offset_native_full_match.py'
    code=(*CODE,runner,complete,str(signed),str(ROOT/'early-roster.json'))
    names=[]
    for role,n in {'fit':3,'design':1,'confirm':1}.items():
        for i in range(1,n+1):
            suffix=f'{role}-tail-{i}'
            ident=BASE+suffix+'-wrong'
            args=('score','--role',role,'--part',f'tail-{i}','--kind','wrong')
            registration=['--after',BASE+suffix+'-true','--require-input',str(ROOT/role/f'tail-{i}'/'true/complete.json')]
            submit(ident,19,136,registration,runner,args,code,authority)
            names.append(ident)
    full=BASE+'full-matched'
    args=['--after',BASE+'full-true','--require-input',str(ROOT/'full-true-complete.json')]
    for n in names:
        args+=['--after',n]
    submit(full,7,44,args,complete,(),code,authority)
    (ROOT/'queue-with-full-matched-control.json').write_text(json.dumps({'tasks':authority,
       'original_registered':str(signed),'no_human_filter_in_correct_or_false_state':True},indent=2)+'\n')
    print([*names,full],flush=True)


def submit(ident,cpus,mem,requirements,program,args,code,authority):
    cmd=[sys.executable,'-B','src/edge_cluster/submit.py',ident,'--gpus','0','--cpus',str(cpus),'--mem',str(mem),'--priority','2']
    cmd+=requirements
    for path in code:
        cmd+=['--code',path]
    cmd+=['--','env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1',EXE,'-Bu',program,*args]
    result=json.loads(subprocess.check_output(cmd,text=True))
    authority[ident]={'after':result['after'],'resources':result['resources'],'priority':result['priority']}


if __name__=='__main__':
    main()
