"""Submit all pre-registered native tests for the two fixed clean-dictionary training scales."""
from queue_job import ROOT,submit
from residual_panel import read
import argparse


def enqueue(scale):
    src=['src/cotrain_formal.py','src/predict_frozen.py','src/deploy_policy.py','src/clean_head.py',
         'src/on_node.sh','notes/cotrain-formal-contract.md']
    key=f'c3-1202-cotrain-formal-{scale}'
    config=f'configs/cotrain-formal-{scale}-v1'
    def task(name,gpu,cpu,mem,p,cmd,code,after=(),status=()):
        receipt=ROOT/'evidence'/(name+'-submission.json')
        if receipt.exists():
            old=read(receipt)
            if old['id']!=name or old['after']!=list(after):raise ValueError('Incompatible prior submission')
        else:submit(name,gpu,cpu,mem,p,cmd,code,after,status)
    if scale=='full':
        task(key+'-freeze-v1',0,8,25,9,['python','-B','src/cotrain_formal.py','freeze','--scale',scale],
             src,['c3-1202-clean-full-cotrain-v1'])
        task(key+'-check-v1',8,32,90,9,['python','-B','src/cotrain_replay_eight.py','--scale',scale],
             [*src,'src/cotrain_replay_eight.py'],[key+'-freeze-v1'])
        before=[key+'-check-v1']
    else:before=['c3-1202-simscale-cotrain-20k-v1']
    for split in ('NAVHARD','TEST','TUNE'):
        name=key+'-'+split.lower()
        outcome=f'evidence/native/cotrain-formal-{scale}-v1/{split}'
        pred=f'runs/cotrain-formal-{scale}-v1/{split}'
        task(name+'-predict-v1',16,51,218,10,['python','-B','-u','src/cotrain_formal.py','predict','--scale',scale,'--split',split],
             src,before,[config+('/DSW-PASS.json' if scale=='20k' else '/TARGET-PASS.json')])
        cmd=['python','-B','-u','src/eval_run.py','--split',split,'--predictions',pred+'/policies.json',
             '--out',outcome,'--workers','27','--shards','2']
        if split=='TUNE':cmd+=['--panel','evidence/native/tune-panels/confirmation.json']
        if split=='NAVHARD':cmd+=['--versions','v2.2']
        task(name+'-score-v1',0,60,208,11,cmd,['src/eval_run.py','src/native/score_many.py','src/on_node.sh','notes/cotrain-formal-contract.md'],
             [name+'-predict-v1'],[pred+'/PASS.json'])
    print('queued',scale,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scale',choices=('20k','full'));enqueue(p.parse_args().scale)
