"""Submit an immutable, project-scoped task to either admitted DLC worker."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from node import MARKER, TASK


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('identifier')
    parser.add_argument('--gpus', type=int, choices=range(17), required=True)
    parser.add_argument('--cpus', type=int, required=True)
    parser.add_argument('--mem', type=int, required=True)
    parser.add_argument('--priority', type=int, default=10)
    parser.add_argument('--no-idle-fill', action='store_true')
    parser.add_argument('--after', action='append', default=[])
    parser.add_argument('--code', action='append', default=[])
    split = sys.argv.index('--')
    args = parser.parse_args(sys.argv[1:split]); command = sys.argv[split+1:]
    code = [TASK/'src/node.py', *(TASK/p for p in args.code)]
    pool = '/mnt/workspace/compute-pool/bin/pool'
    argv = [pool, 'submit', '--id',args.identifier,'--group','c4-vla1202','--gpus',str(args.gpus),'--cpus',str(args.cpus),'--mem-gb',str(args.mem),'--priority',str(args.priority),'--cwd',str(TASK),'--require-path',str(MARKER)]
    if args.no_idle_fill:
        argv.append('--no-fill')
    for key in ('PYTHONDONTWRITEBYTECODE=1','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1'):
        argv.extend(['--env',key])
    for dep in args.after: argv.extend(['--after',dep])
    for p in dict.fromkeys(code): argv.extend(['--code',str(p)])
    argv.extend(['--','{python}','-B',str(TASK/'src/node.py'),'run',*command])
    output = subprocess.check_output(argv, text=True)
    record = json.loads(output)
    target = TASK/'records'/'tasks';target.mkdir(exist_ok=True)
    (target/(args.identifier+'.json')).write_text(json.dumps(record, indent=2)+'\n')
    print(args.identifier,record['submitted'],record['resources'])


if __name__ == '__main__': main()
