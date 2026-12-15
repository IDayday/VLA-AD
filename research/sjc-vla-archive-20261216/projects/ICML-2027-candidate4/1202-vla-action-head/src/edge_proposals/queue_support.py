"""Stage the paper's action-matched value experiment on the two assigned DLC jobs."""
import argparse
from pathlib import Path
import subprocess
import sys

TASK=Path(__file__).resolve().parents[2]
A,B='dlch36bkb1sl1c3u','dlc1y655hnd6ohva'
ROOT='runtime/edge-own-support/'
BASE=['src/edge_proposals/'+n+'.py' for n in ('own_support','support_eval','data','model','train')]+['research/edge-own-support.md','src/score_candidates.py','src/score_navsim.py']
EXE='src/edge_proposals/own_support.py';EVAL='src/edge_proposals/support_eval.py'


def submit(name,node,cores,gpu,required,command,priority):
    job='c4-edge-1204-support-'+name
    seen=TASK/'records/edge-cluster/tasks'/(job+'.json')
    if seen.exists():return
    args=[sys.executable,'-B','src/edge_cluster/submit.py',job,'--job',node,'--cpus',str(cores),'--gpus',str(gpu),'--mem','210' if gpu else '120','--priority',str(priority)]
    for f in BASE:args+=['--code',f]
    for req in required:args+=['--require-input',ROOT+req]
    subprocess.run([*args,'--','{python}','-B',*command],cwd=TASK,check=True,stdout=subprocess.DEVNULL);print(job,flush=True)


def evaluate(group,trainproof):
    for role in ('design','confirm'):
        r='evaluation/'+group+'/'+role+'/'
        deps=[role+'/captures.json',trainproof]+(['design/freeze.json'] if role=='confirm' else [])
        if group!='main' and role=='confirm':deps+=['evaluation/'+group+'/design/summary.json']
        cmd=['--role',role,'--group',group];prefix=group+'-'+role+'-'
        submit(prefix+'export',A,9,0,deps,[EVAL,'export',*cmd,'--threads','6'],-7)
        for v,node in [('v1',A),('v2',B)]:submit(prefix+v,node,39,0,[r+'commands.json'],[EVAL,v,*cmd,'--workers','35'],-7)
        submit(prefix+'report',A,4,0,[r+'v1/complete.json',r+'v2/complete.json'],[EVAL,'report',*cmd],-8)


def main():
    for role,node in [('fit',A),('design',B),('confirm',B)]:
        deps=['engineering.json','smoke/evaluation/commands.json']+(['design/freeze.json'] if role=='confirm' else [])
        submit('capture-'+role,node,22,0,deps,[EXE,'captures','--role',role],-8)
    submit('menu',A,4,0,['fit/captures.json'],[EXE,'menu'],-7)
    for v,node in [('v1',A),('v2',B)]:submit('label-'+v,node,51,0,['fit/menu.json'],[EXE,v,'--workers','46'],-7)
    submit('align',A,10,0,['fit/native-v1/complete.json','fit/native-v2/complete.json'],[EXE,'labels','--threads','5'],-7)
    submit('critic-grid',B,54,16,['fit/labels-complete.json'],[EXE,'grid'],-3)
    evaluate('main','fit/critic-grid.json')


def external(arm):
    typ='teacher-on-student' if arm=='soft-student' else 'teacher-on-teacher-replay'
    needed=[f'{typ}/{bone}/winner-{seed}/complete.json' for bone in ('release','sft-g2') for seed in (271011,271012)]
    submit('critic-'+arm,B,40,16,['fit/labels-complete.json',*needed],[EXE,'external','--arm',arm],-2)
    evaluate(arm,'fit/external-'+arm+'.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--external',choices=['soft-student','soft-teacher-replayed']);a=p.parse_args()
    external(a.external) if a.external else main()
