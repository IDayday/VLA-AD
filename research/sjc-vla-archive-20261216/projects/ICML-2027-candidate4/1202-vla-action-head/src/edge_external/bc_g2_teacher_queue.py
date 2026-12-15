"""Register the authenticated source-label continuation and paired native tests."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from bc_g2_teacher_source import OUT, PLAN, TASK, digest, read, verify, write

ROOT=TASK/'src/edge_external'
NODE='dlc1y655hnd6ohva'
STEM='c4-e4-bc-g2-teacher-continuation'
GROUP='c4-vla1202-edge'


def check_smoke():
    names=('teacher','recorded')
    folders=[OUT/'smoke'/arm/'270991' for arm in names]
    accepted=[read(p/'complete.json') for p in folders]
    design=digest(PLAN)
    code=digest(ROOT/'bc_g2_teacher_training.py')
    for folder,receipt,arm in zip(folders,accepted,names,strict=True):
        verify(folder/'weights.pt',receipt['weights'])
        identity=receipt['identity']
        if (receipt['updates']!=1 or receipt['source_rows']!=8 or identity['arm']!=arm or identity['design']!=design
                or not identity['smoke'] or identity['program']!=code):
            raise ValueError('Missing matched actual eight-input DSW gate')
    for k in ('actual_tokens','order'):
        if accepted[0][k]!=accepted[1][k]:
            raise ValueError('The teacher/recorded gate did not see the same source inputs')
    w=[torch.load(folder/'weights.pt',map_location='cpu',weights_only=True) for folder in folders]
    initial_path=TASK/read(PLAN)['same_seed_optimizer_proof']['270991']['weights']['weights']
    initial=torch.load(initial_path,map_location='cpu',weights_only=True)
    changes=[max(float((actual[key]-initial[key]).abs().max()) for key in actual) for actual in w]
    diverged=max(float((w[0][key]-w[1][key]).abs().max()) for key in w[0])
    if not np.isfinite(changes).all() or min(*changes,diverged)<=0:
        raise ValueError('Real updates must move both arms and differ only through the label')
    out=OUT/'smoke/accepted.json'
    write(out,{'source':design,'actual_real_tokens':accepted[0]['actual_tokens'],
               'same_update_order':accepted[0]['order'],'updates_per_arm':1,
               'weights_changed_abs_max':dict(zip(names,changes,strict=True)),
               'teacher_vs_recorded_abs_max_weight':diverged,
               'per_arm':{arm:digest(folder/'complete.json') for arm,folder in zip(names,folders,strict=True)}})
    return out


def submit():
    accepted=check_smoke()
    code=[ROOT/name for name in ('bc_g2_teacher_continue.sh','bc_g2_teacher_source.py','bc_g2_teacher_training.py','bc_g2_teacher_evaluate.py')]
    code += [TASK/p for p in ('src/edge_target_explore/bc_expand.py','src/edge_target_explore/anchor_actor.py',
        'src/edge_target_explore/readout.py','src/edge_student/train.py','src/edge_evening/official.py',
        'src/edge_full_controls/features.py','src/edge_waymo/extension_heads.py','src/score_policies.py',
        'research/edge-external-bc-g2-teacher-continuation.md')]
    proposed=(('launch',16,44,280,-12,(),(PLAN,accepted)),('export',0,14,28,-18,('launch',),(OUT/'trained/complete.json',)),
              ('v1',0,36,130,-18,('export',),(OUT/'official/TEST/online-bridge.json',)),
              ('v2',0,36,130,-18,('export',),(OUT/'official/TEST/online-bridge.json',)),
              ('waymo',0,15,64,-18,('export',),(OUT/'official/TEST/online-bridge.json',)),
              ('stats',0,10,32,-18,('v1','v2','waymo'),(OUT/'WOD/complete.json',)))
    tasks=[]
    for action,gpus,cpus,memory,priority,after,requirements in proposed:
        key=f'{STEM}-{action}'
        option=[sys.executable,'-B','src/edge_cluster/submit.py',key,'--group',GROUP,
                '--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(memory),'--priority',str(priority)]
        if gpus:
            option+=['--job',NODE]
        for f in code:
            option+=['--code',str(f.relative_to(TASK))]
        for dependency in after:
            option+=['--after',f'{STEM}-{dependency}']
        for item in requirements:
            option+=['--require-input',str(item.relative_to(TASK))]
        signed=TASK/'records/edge-cluster/tasks'/f'{key}.json'
        if not signed.is_file():
            subprocess.run([*option,'--','bash','src/edge_external/bc_g2_teacher_continue.sh',action],
                           cwd=TASK,check=True,stdout=subprocess.DEVNULL)
        tasks.append(key)
    write(OUT/'queue.json',{'tasks':tasks,'formal_gpu_node':NODE,'group':GROUP,'smoke':digest(accepted),'design':digest(PLAN),
                           'HUG_rule':'Only a full unchanged native v2 >= 92 advances; registered fixed matched 32.'})
    print('formal',tasks,flush=True)


if __name__=='__main__':
    submit()
