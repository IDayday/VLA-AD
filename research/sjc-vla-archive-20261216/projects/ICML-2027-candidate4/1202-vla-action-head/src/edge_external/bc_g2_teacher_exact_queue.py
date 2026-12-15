"""Reuse accepted paired training and rerun only the readout with the actual deployment backend."""

from pathlib import Path
import shutil
import subprocess
import sys

from bc_g2_teacher_source import OUT, TASK, digest, read, utc, write
from bc_g2_teacher_queue import STEM, GROUP
from promote_navsafe_balanced import POOL,SPECS,task_file,unclaimed

ROOT=TASK/'src/edge_external'
OLD=POOL/'results'/f'{STEM}-export.json'
ARCHIVE=SPECS.parent/'edge-external-bc-g2-teacher-exact-cpu-recovery'
NAV=OUT/'official/TEST'

def recover():
    original=read(OLD)
    failed=POOL/'claims'/f'{STEM}-export/output.log'
    accepted=POOL/'results'/f'{STEM}-launch.json'
    evidence=read(accepted)
    if original['status']!='FAILED' or evidence['status']!='COMPLETE' or 'Online actual NAVSIM commands disagree' not in failed.read_text():
        raise ValueError('Only the known CPU-vs-PPU readout mismatch can use this recovery')
    if any((NAV/f'native-{proto}').is_dir() for proto in ('v1','v2')):
        raise ValueError('An already accepted score must keep its exact inputs')
    if ARCHIVE.exists():
        raise FileExistsError(ARCHIVE)
    ARCHIVE.mkdir()
    old_code=read(SPECS/f'{STEM}-export.json')
    queue=read(OUT/'queue.json')
    archived={}
    snapshot={}
    try:
        for action in ('v1','v2','waymo','stats'):
            ident=f'{STEM}-{action}'
            path=task_file(ident)
            if not unclaimed(ident) or digest(path)!=digest(SPECS/path.name):
                raise ValueError(f'The existing evaluator was already taken or changed: {ident}')
            snapshot[ident]=path
        for ident,path in snapshot.items():
            archived[ident]=digest(path)
            path.rename(ARCHIVE/path.name)
        shutil.copy2(OLD,ARCHIVE/'failed-export-result.json')
        shutil.copy2(failed,ARCHIVE/'failed-export.log')
        artifacts=NAV/'failed-gpu-readout'
        artifacts.mkdir()
        exports=read(NAV/'exports.json')
        for name,identity in exports['files'].items():
            p=NAV/f'{name}.json'
            if digest(p)!=identity:
                raise ValueError('Unexpected GPU forecast change prior to preserving it')
            p.rename(artifacts/p.name)
        (NAV/'exports.json').rename(artifacts/'exports.json')
        combinations=(('export',22,68,('launch',),('trained/complete.json',)),
                      ('v1',36,130,('export',),('official/TEST/online-bridge.json',)),
                      ('v2',36,130,('export',),('official/TEST/online-bridge.json',)),
                      ('waymo',15,64,('export',),('official/TEST/online-bridge.json',)),
                      ('stats',10,32,('v1','v2','waymo'),('WOD/complete.json',)))
        tasks=[f'{STEM}-launch']
        for stage,cpus,memory,deps,files in combinations:
            task=f'{STEM}-{stage}-cpu-v2'
            args=[sys.executable,'-B','src/edge_cluster/submit.py',task,'--group',GROUP,
                  '--gpus','0','--cpus',str(cpus),'--mem-gb',str(memory),'--priority','-18']
            for code,value in old_code['code_files'].items():
                file=Path(code.replace('{workspace}',str(TASK.parents[1]),1))
                if digest(file)!=value:
                    raise ValueError(f'Old signed deployment code changed: {file}')
                if file.name!='node.py':
                    args+=['--code',str(file.relative_to(TASK))]
            args+=['--code','src/edge_external/bc_g2_teacher_exact_export.py']
            for d in deps:
                args+=['--after',f'{STEM}-{d}'+('' if d=='launch' else '-cpu-v2')]
            for file in files:
                args+=['--require-input',str((OUT/file).relative_to(TASK))]
            args+=['--require-input',str((ARCHIVE/'receipt.json').relative_to(TASK))]
            cmd=['bash','src/edge_external/bc_g2_teacher_continue.sh',stage]
            if stage=='export':
                cmd=['bash','-c','exec /mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python -Bu src/edge_external/bc_g2_teacher_exact_export.py']
            subprocess.run([*args,'--',*cmd],cwd=TASK,check=True,stdout=subprocess.DEVNULL)
            tasks.append(task)
        write(ARCHIVE/'receipt.json',{'time':utc(),'source_training_untouched':digest(accepted),
              'previous_genuine_dlc_gpu_export_archive':digest(artifacts/'exports.json'),
              'archived_waiting_definitions':archived,'new_tasks':tasks,
              'reason':'Reference forecasts first generated on PPU differed up to 0.233 mm/sample on the actual CPU actor path. Recompute entire official NAVTEST using the online CPU backend and the exact original trained weights. No score or treatment was selected.'})
        write(OUT/'queue.json',{**queue,'tasks':tasks,'recovery':digest(ARCHIVE/'receipt.json')})
    except BaseException:
        if not (ARCHIVE/'receipt.json').exists():
            for task,path in snapshot.items():
                if not path.exists() and (ARCHIVE/path.name).is_file():
                    shutil.copy2(ARCHIVE/path.name,path)
        raise

if __name__=='__main__':
    recover()
