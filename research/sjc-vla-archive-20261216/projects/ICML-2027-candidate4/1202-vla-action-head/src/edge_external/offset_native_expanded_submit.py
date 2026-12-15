"""Register signed independent CPU-only expanded native source evaluation batches."""

import json
import subprocess
import sys
from pathlib import Path

ROOT=Path('runtime/edge-external/offset-native-IDM/expanded')
BASE='c4-e4-offset-expanded-'
ROLES=('fit','design','confirm')
SCRIPT='src/edge_external/offset_native_expanded.py'
CODE=(SCRIPT,'src/edge_external/offset_native_cache.py','src/edge_external/offset_native_action_labels.py',
      'src/edge_external/proposal_ensemble_actor.py','src/edge_target_explore/navhard_selector_actor.py',
      'src/edge_target_explore/navhard_six_drivor_actor.py','src/edge_target_explore/readout.py',
      'research/edge-external-offset-expanded-labels.md',str(ROOT/'registered-inputs.json'),
      str(ROOT/'relative-geometry-acceptance.json'))
EXE='/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python'


def definitions():
    jobs={}
    for role in ROLES:
        jobs[f'{role}-export']=(12,68,-13,(),(f'runtime/edge-source-recovery/captures/{role}/complete.json',),('export','--role',role))
    jobs['freeze-roster']=(8,75,-13,tuple(f'{role}-export' for role in ROLES),
                           tuple(ROOT/role/'forecast.json' for role in ROLES),('cohort',))
    for role in ROLES:
        jobs[f'{role}-early-true']=(19,136,-13,('freeze-roster',),(ROOT/'early-roster.json',),
                                    ('score','--role',role,'--part','early','--kind','true'))
    jobs['early-true']=(7,40,-13,tuple(f'{role}-early-true' for role in ROLES),
                        tuple(ROOT/role/'early/true/complete.json' for role in ROLES),('early-true',))
    for role in ROLES:
        jobs[f'{role}-early-wrong']=(19,136,-12,(f'{role}-early-true',),(ROOT/role/'early/true/complete.json',),
                                     ('score','--role',role,'--part','early','--kind','wrong'))
    jobs['early-matched']=(7,44,-12,('early-true',*tuple(f'{role}-early-wrong' for role in ROLES)),
                          tuple(ROOT/role/'early/wrong/complete.json' for role in ROLES),('early-matched',))
    names=[]
    for role,count in {'fit':3,'design':1,'confirm':1}.items():
        for i in range(1,count+1):
            label=f'{role}-tail-{i}-true'
            jobs[label]=(19,136,1,('early-matched',),(ROOT/'early-matched-complete.json',),
                          ('score','--role',role,'--part',f'tail-{i}','--kind','true'))
            names.append(label)
    jobs['full-true']=(7,44,1,tuple(names),(),('full-true',))
    return jobs


def submit():
    tasks={}
    for name,(cpus,mem,priority,deps,required,call) in definitions().items():
        ident=BASE+name
        argv=[sys.executable,'-B','src/edge_cluster/submit.py',ident,'--gpus','0','--cpus',str(cpus),'--mem',str(mem),'--priority',str(priority)]
        for x in deps:
            argv+=['--after',BASE+x]
        for x in required:
            argv+=['--require-input',str(x)]
        for x in CODE:
            argv+=['--code',x]
        argv+=['--','env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1',
               EXE,'-Bu',SCRIPT,*call]
        doc=json.loads(subprocess.check_output(argv,text=True))
        tasks[doc['id']]={'after':doc['after'],'resources':doc['resources'],'priority':doc['priority']}
    (ROOT/'queued.json').write_text(json.dumps({'tasks':tasks,'scope':'CPU-only true moved and matched wrong-parent no-human-filter control'},indent=2)+'\n')
    print(list(tasks))


if __name__=='__main__':
    submit()
