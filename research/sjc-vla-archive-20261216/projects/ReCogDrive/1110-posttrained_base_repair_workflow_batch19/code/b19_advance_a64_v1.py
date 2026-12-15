"""Await own initial scientific acceptance, then DSW smoke and immutable A64 DAG."""
from b19_common import *
import argparse,subprocess

def submit(ident,script,args,gpus,cpus,mem,priority,after=(),requirements=()):
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group','b19_stage1_v1',
         '--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority',str(priority),'--cwd',str(W)]
    dependencies=[ROOT/'code/b19_common.py',ROOT/'code/b19_model_v1.py',ROOT/'code/b19_metric_v1.py',
        B16/'frozen/train_v1/b13_common.py']+list((ROOT/'frozen/protocol_v1').glob('*.py'))
    for p in dependencies:cmd+=['--code',str(p)]
    for dep in after:cmd+=['--after',dep]
    for path,status in requirements:cmd+=['--require-status',str(path)+'='+status]
    cmd+=['--','{python}','-u','-B',str(script)]+args
    p=subprocess.run(cmd,capture_output=True,text=True);assert p.returncode==0,p.stderr
    return json.loads(p.stdout)

def main(branch):
    root=branch_root(branch);manifest=root/'pairs/A64/CASES.json'
    print('B19_WAITING_INITIAL_SCIENTIFIC_ACCEPTANCE',branch,flush=True)
    while not manifest.exists():time.sleep(15)
    m=read(manifest);tag=branch.lower();rows=[]
    assert m['scenes']==len(m['cases'])
    if not m['cases']:
        save(root/'pairs/FULL_A64_ACCEPTANCE_V1.json',dict(status='PASS_B19_FULL_A64_GT',scenes=0,qualified=0,
             skipped='all own initial endpoints already qualified',branch=branch))
    else:
        marker=root/'pairs/workers/A64/DSW_v2/rank000/COMPLETE.json'
        if not marker.exists():
            with (root/'pairs/A64/DSW.log').open('x') as log:
                subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b19_pairs_v2.py'),'worker','--branch',branch,
                    '--phase','A64','--scope','DSW_v2','--world','1'],stdout=log,stderr=subprocess.STDOUT,check=True)
        d=read(marker);assert d['steps']==4 and d['engineering_only'] and d['frozen_parameters_verified']
        print('B19_A64_DSW_PASS',branch,m['scenes'],flush=True)
        real=f'b19_{tag}_GT_A64_real16_v1';gate=f'b19_{tag}_GT_A64_real16_accept_v1'
        rows.append(submit(real,ROOT/'code/b19_pairs_v2.py',['pool','--branch',branch,'--phase','A64','--scope','real16','--world','16'],16,96,256,50,
             requirements=[(marker,'COMPLETE_B19_PAIR_WORKER')]))
        rows.append(submit(gate,ROOT/'code/b19_pair_accept_v1.py',['real16','--branch',branch,'--phase','A64'],0,8,16,40,after=[real]))
        ids=[]
        for j in range(6):
            ident=f'b19_{tag}_GT_A64_p{j:02d}_v1';ids.append(ident)
            rows.append(submit(ident,ROOT/'code/b19_pairs_v2.py',['pool','--branch',branch,'--phase','A64','--scope','formal','--pool',str(j),'--world','96'],16,96,256,90,
                after=[gate],requirements=[(root/'acceptance/REAL16_A64_V1.json','PASS_B19_GT_REAL16_UPDATED_BASE')]))
        rows.append(submit(f'b19_{tag}_GT_A64_full_accept_v1',ROOT/'code/b19_pair_accept_v1.py',['full','--branch',branch,'--phase','A64'],0,8,16,40,after=ids))
    rows.append(submit(f'b19_{tag}_library_build_v1',ROOT/'code/b19_library_v1.py',['all','--branch',branch],0,16,32,50,
         requirements=[(root/'pairs/FULL_A64_ACCEPTANCE_V1.json','PASS_B19_FULL_A64_GT')]))
    save(root/'resources/A64_AND_LIBRARY_TASKS_V1.json',dict(status='SUBMITTED_B19_A64_AND_LIBRARY_DAG',tasks=rows,scenes=m['scenes']))
    print('B19_A64_AND_LIBRARY_DAG_SUBMITTED',branch,m['scenes'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
