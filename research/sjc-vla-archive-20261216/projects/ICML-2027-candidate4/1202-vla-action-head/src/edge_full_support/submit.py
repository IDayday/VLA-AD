"""Queue the full-generator fixed-support calibration and its native benchmark checks."""
from pathlib import Path
import subprocess
import sys

TASK=Path(__file__).resolve().parents[2]
A='dlch36bkb1sl1c3u';B='dlc1y655hnd6ohva';BASE='runtime/edge-full-support/'
EVAL='src/edge_full_support/evaluate.py';TRAIN='src/edge_full_support/calibrate.py'
CODES=[EVAL,TRAIN,'src/edge_proposals/model.py','src/edge_proposals/full_eval.py','src/edge_proposals/full_fit.py',
       'src/score_candidates.py','src/score_policies.py','src/score_navsim.py','research/edge-full-support-calibration.md']

def submit(name,node,gpu,cores,priority,requires,argv):
    id_='c4-edge-1204-full-support-'+name
    if (TASK/'records/edge-cluster/tasks'/(id_+'.json')).is_file():return
    cmd=[sys.executable,'-B','src/edge_cluster/submit.py',id_,'--job',node,'--gpus',str(gpu),'--cpus',str(cores),'--mem','130','--priority',str(priority)]
    for code in CODES:cmd+=['--code',code]
    for receipt in requires:cmd+=['--require-input',receipt]
    subprocess.run([*cmd,'--','{python}','-B',*argv],cwd=TASK,check=True,stdout=subprocess.DEVNULL)
    print(id_,flush=True)

def main():
    seed_paths=lambda role:[BASE+f'{role}/sft-g2/winner-{seed}/complete.json' for seed in (271011,271012)]
    submit('fit',A,16,40,-2,[BASE+'engineering/training.json',BASE+'engineering/inference.json',BASE+'fit/native-v1/complete.json',BASE+'fit/native-v2/complete.json',*seed_paths('fit')],[TRAIN,'grid'])
    for role in ('design','confirm'):
        req=[BASE+'trained/complete.json',*seed_paths(role)]
        if role=='confirm':req.append(BASE+'design/freeze.json')
        root=BASE+'evaluation/'+role+'/'; opts=['--role',role]
        submit(role+'-commands',A,0,9,-8,req,[EVAL,'panel',*opts])
        for v,node in [('v1',A),('v2',B)]:submit(role+'-'+v,node,0,35,-8,[root+'commands.json'],[EVAL,'score',*opts,'--protocol',v,'--workers','30'])
        submit(role+'-summary',A,0,4,-9,[root+v+'/complete.json' for v in ('v1','v2')],[EVAL,'summary',*opts])
    for split,node in [('TEST',A),('NAVHARD',B)]:
        label=split.lower();root=BASE+'evaluation/'+split+'/';binding=f'runtime/edge-full-controls/benchmark-v1/{split}/sft-g2/input-binding.json'
        submit(label+'-commands',node,0,24,-7,[BASE+'design/freeze.json',binding],[EVAL,'export','--split',split,'--threads','12'])
        for v,scoring_node in ([('v1',A),('v2',B)] if split=='TEST' else [('navhard',B)]):
            submit(label+'-'+v,scoring_node,0,46,-6,[root+'exports.json'],[EVAL,'official','--split',split,'--protocol',v,'--workers','42'])

if __name__=='__main__':main()
