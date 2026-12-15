"""Launch the full-A current-action scorer and native primary endpoints on the assigned jobs."""
import argparse
from pathlib import Path
import subprocess
import sys

TASK=Path(__file__).resolve().parents[2];A='dlch36bkb1sl1c3u';B='dlc1y655hnd6ohva';R='runtime/edge-scale-support/'
DATA='src/edge_full_support/scale_data.py';FIT='src/edge_full_support/scale_fit.py';EVAL='src/edge_full_support/scale_eval.py';DENSE='src/edge_full_support/scale_context.py'

def submit(suffix,node,c,g,pri,required,argv,extra=()):
    n='c4-edge-1204-scale-'+suffix
    if (TASK/'records/edge-cluster/tasks'/(n+'.json')).is_file():return
    args=[sys.executable,'-B','src/edge_cluster/submit.py',n,'--job',node,'--gpus',str(g),'--cpus',str(c),'--mem',str(160 if g else 120),'--priority',str(pri)]
    for f in dict.fromkeys([DATA,FIT,EVAL,'src/edge_full_support/calibrate.py','src/edge_proposals/model.py','src/score_candidates.py','src/score_policies.py','research/edge-scaled-support.md',*extra]):args+=['--code',f]
    for f in required:args+=['--require-input',f]
    subprocess.run([*args,'--','{python}','-B',*argv],cwd=TASK,stdout=subprocess.DEVNULL,check=True)

def data():
    end=[]
    for i in range(16):
        d=R+f'part-{i:02}/';node=A if i%2==0 else B;submit(f'menu-{i:02}',node,4,0,12,[d+'complete.json'],[DATA,'menu','--part',str(i)])
        for j,v in enumerate(('v1','v2')):
            other=A if (i+j)%2==0 else B;submit(f'native-{i:02}-{v}',other,49,0,13,[d+'native-menu.json'],[DATA,v,'--part',str(i),'--workers','44']);end.append(d+'native-'+v+'/complete.json')
        end.append(d+'teacher-complete.json')
    submit('pack',A,9,0,4,end,[DATA,'pack'])

def evaluate(g):
    extra=(DENSE,'research/edge-action-context-distillation.md') if g=='aux' else ()
    req=[R+'packed/complete.json',R+'engineering/eval-smoke.json',R+'engineering/smoke.json']
    if g=='teacher':req+=['runtime/edge-world-teacher/full-native/'+v+'-complete.json' for v in ('v1','v2')]
    if g=='aux':req+=[R+'context/complete.json',R+'engineering/smoke-aux.json']
    submit('critics-'+g,A,45,16,3,req,[FIT,'grid','--group',g],extra)
    prefix=R+'evaluation/'+g+'/';opts=['--group',g]
    submit(g+'-B-commands',A,22,0,5,[R+'trained/'+g+'-complete.json'],[EVAL,'export',*opts,'--role','design','--threads','12'],extra)
    for v,node in [('v1',A),('v2',B)]:submit(g+'-B-'+v,node,44,0,5,[prefix+'design/exports.json'],[EVAL,'score',*opts,'--role','design','--protocol',v,'--workers','40'],extra)
    submit(g+'-B-freeze',A,4,0,3,[prefix+'design/native-'+v+'/complete.json' for v in ('v1','v2')],[EVAL,'freeze',*opts],extra)
    for split,node in [('TEST',A),('NAVHARD',B)]:
        bind='runtime/edge-full-controls/benchmark-v1/'+split+'/sft-g2/input-binding.json';key=split.lower();
        submit(g+'-'+key+'-commands',node,24,0,4,[prefix+'design/freeze.json',bind],[EVAL,'export',*opts,'--role',split,'--threads','12'],extra)
        for v,owner in ([('v1',A),('v2',B)] if split=='TEST' else [('navhard',B)]):submit(g+'-'+key+'-'+v,owner,49,0,4,[prefix+split+'/exports.json'],[EVAL,'score',*opts,'--role',split,'--protocol',v,'--workers','44'],extra)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['base','aux']);a=p.parse_args()
    if a.phase=='base':data();evaluate('base');evaluate('teacher')
    else:
        submit('pack-action-context',A,12,0,5,[R+'packed/complete.json',*[R+f'part-{i:02}/teacher-complete.json' for i in range(16)]],[DENSE,'pack'],(DENSE,'research/edge-action-context-distillation.md'));evaluate('aux')
