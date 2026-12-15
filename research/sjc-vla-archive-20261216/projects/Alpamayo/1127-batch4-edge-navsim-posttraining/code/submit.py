"""Submit each immutable run to the shared pool, pinned to the assigned DLC job."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

task=Path(__file__).resolve().parents[1]
pool=task.parent.parent/'compute-pool/bin/pool'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('attempt')
    parser.add_argument('groups', nargs='+',choices=['g1','g2','g3','g4'])
    args=parser.parse_args()
    if not args.attempt.isalnum(): raise ValueError(args.attempt)
    jobs=json.loads((task/'configs/nodes.json').read_text())
    for group in args.groups:
        job=jobs[group]
        ident=f'edge1127-b4-{group}-{args.attempt}'
        target=task/'records'/ident
        target.mkdir(exist_ok=False)
        files=[task/'code'/n for n in ('train.sh','pool_entry.sh','navsim_data.py','audit_training.py','environment.sh','prepare.py','isolated_env.py')]
        files += [task/'configs'/f'{group}.yaml',task/'configs/nodes.json',task/'work/index/summary.json']
        for p in files: shutil.copy2(p,target/p.name)
        hashes={str(f.relative_to(task)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        (target/'sha256.json').write_text(json.dumps(hashes,indent=2))
        run=task/'runs'/f'{group}-{args.attempt}'
        if run.exists(): raise FileExistsError(run)
        cmd=[pool,'submit','--id',ident,'--group','edge1127-batch4','--cpus','140','--mem-gb','1100','--gpus','16','--exclusive','--priority','1',
             '--require-path',f'/dev/shm/alpamayo-b4/{job}','--cwd',task]
        for p in files: cmd.extend(['--code',p])
        cmd.extend(['--','/bin/bash',task/'code/pool_entry.sh',group,f'paths.output_dir={run}'])
        result=subprocess.run(list(map(str,cmd)),check=True,capture_output=True,text=True)
        (target/'submission.txt').write_text(result.stdout)
        print(ident,job,result.stdout.strip(),flush=True)
if __name__=='__main__':main()
