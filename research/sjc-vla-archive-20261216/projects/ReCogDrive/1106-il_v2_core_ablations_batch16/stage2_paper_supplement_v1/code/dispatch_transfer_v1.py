"""Shared pool only: frozen-model HUGSIM and navhard, bounded episode chunks."""
from pathlib import Path
import argparse
import json
import subprocess
from s201_actual_matching_v1 import read,ref,save

S=Path(__file__).resolve().parents[1]
POOL='/mnt/workspace/compute-pool/bin/pool'


def main(root,prefix,hugjob,navjob,priority):
    root=Path(root).resolve()
    assert root.is_relative_to(S.parent)
    raw=read(root/'resources/RAW_PREFLIGHT.json')
    assert raw['status'] in ['PASS_K32_RAW_PREFLIGHT','PASS_RL_K32_RAW_PREFLIGHT']
    assert read(root/'resources/DSW_SMOKE.json')['status']=='PASS_K32_HUGSIM_DSW'
    assert read(root/'navhard/DSW_generate_GATE.json')['status'] in ['PASS_B13_IL_NAVHARD_CHAIN_GATE','PASS_B16_RL_NAVHARD_CHAIN_GATE']
    group='b16_transfer_'+prefix
    h=root/'code'/hugjob;n=root/'code'/navjob
    assert 'max_formal_episodes_per_worker' in h.read_text()
    codes=list((root/'frozen/train_v1').glob('*.py'))
    codes+=list((root/'frozen/navhard_v1').glob('*.py'))
    frozen='hugsim_v2' if 'hugsim_v2' in h.read_text() else 'hugsim_v1'
    codes+=list((root/'frozen'/frozen).glob('*.py'))
    codes+=[root/'resources/MODEL_FINAL.json',root/'resources/FINAL_MODEL.json',h,n,root/'code/accept_hugsim.py']
    def submit(tail,gpus,cpus,memory,p,after,command):
        ident='b16_'+prefix+'_'+tail+'_v1';receipt=root/'resources/tasks'/(ident+'.json')
        if receipt.exists():assert read(receipt)['group']==group;return ident
        cmd=[POOL,'submit','--id',ident,'--group',group,'--gpus',str(gpus),'--cpus',str(cpus),
             '--mem-gb',str(memory),'--priority',str(p),'--stall-seconds','1200']
        for parent in after:cmd+=['--after',parent]
        for code in codes:cmd+=['--code',str(code)]
        result=json.loads(subprocess.check_output(cmd+['--']+list(map(str,command)),text=True));save(receipt,result);return ident
    real=submit('HUG_real16',16,160,512,priority,[],
                ['{python}','-u','-B',h,'launch','--phase','real16','--workers','64','--token','real16_v1'])
    hug=[]
    # At most 8 episodes per worker × 64 workers per task. Nine chunks cover
    # 4,360 distinct units; per-episode atomic ownership prevents duplicates.
    for chunk in range(9):
        hug.append(submit(f'HUG_p{chunk:02d}',16,160,512,priority+5,[real],
            ['{python}','-u','-B',h,'launch','--phase','formal','--workers','64','--token',f'formal_p{chunk:02d}_v1']))
    accepted=submit('HUG_accept',0,8,48,priority-2,hug,
                    ['{python}','-u','-B',root/'code/accept_hugsim.py'])
    nav_real=submit('NAV_real16',16,96,256,priority,[],
                    ['{python}','-u','-B',n,'run','--scope','real16','--kind','policy'])
    policy=submit('NAV_policy',16,96,256,priority+5,[nav_real],
                  ['{python}','-u','-B',n,'run','--scope','formal','--kind','policy'])
    metric=submit('NAV_metric',0,96,384,priority+3,[policy],
                  ['{python}','-u','-B',n,'run','--scope','formal','--kind','metric','--workers','80'])
    save(root/'resources/TASK_GRAPH_V1.json',dict(
        status='SUBMITTED_FROZEN_TRANSFER_REAL16_AND_FULL_EVALUATION',group=group,
        model=ref(root/'resources/MODEL_FINAL.json'),tasks=[real,*hug,accepted,nav_real,policy,metric],
        bounded_HUGSIM_chunks=9,max_episodes_per_worker=8,
        priority=priority,shared_dynamic_queue=True,no_new_training=True,
        no_node_binding=True,no_other_experiment_as_artificial_prerequisite=True))
    print('FROZEN_MODEL_TRANSFER_TASKS_SUBMITTED',prefix,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--prefix',required=True)
    p.add_argument('--hugsim-job',required=True);p.add_argument('--navhard-job',required=True)
    p.add_argument('--priority',type=int,default=180);a=p.parse_args()
    main(a.root,a.prefix,a.hugsim_job,a.navhard_job,a.priority)
