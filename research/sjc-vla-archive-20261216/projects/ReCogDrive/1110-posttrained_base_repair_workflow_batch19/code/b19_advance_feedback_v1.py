"""Wait local scientific gates, then verify DSW and enqueue the remaining own-Base DAG."""
from b19_common import *
from b19_advance_a64_v1 import submit
import argparse,subprocess

def main(branch):
    root=branch_root(branch);tag=branch.lower();config=str(ROOT/f'configs/{branch}_K32_L1_S20261027.json')
    paths=[root/'library/COMPLETE.json',root/'input_cache_post/v1/COMPLETE.json',root/'acceptance/A3_FACTORY_DSW_V1.json']
    print('B19_AWAIT_LIBRARY_AND_POST384',branch,flush=True)
    while not all(p.exists() for p in paths):time.sleep(15)
    marker=root/'acceptance/FEEDBACK_DSW_V1.json'
    if not marker.exists():
        out=root/'feedback/DSW';out.mkdir(parents=True,exist_ok=True)
        with (out/'worker.log').open('x') as log:
            subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b19_feedback_v1.py'),'DSW','--branch',branch],stdout=log,stderr=subprocess.STDOUT,check=True)
        with (out/'accept.log').open('x') as log:
            subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b19_feedback_accept_v1.py'),'DSW','--branch',branch],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert read(marker)['status']=='PASS_B19_OWN_FULL_FEEDBACK_DSW'
    print('B19_NEW_LIBRARY_FEEDBACK_DSW_PASS',branch,flush=True)
    rows=[]
    def put(ident,script,args,gpus,cpus,mem,priority,after=(),requirements=()):
        rows.append(submit(ident,ROOT/'code'/script,args,gpus,cpus,mem,priority,after,requirements))
        return ident
    real=put(f'b19_{tag}_feedback_real16_v1','b19_feedback_v1.py',['pool','--branch',branch,'--scope','real16'],16,144,384,60,requirements=[(marker,'PASS_B19_OWN_FULL_FEEDBACK_DSW')])
    accept=put(f'b19_{tag}_feedback_real16_accept_v1','b19_feedback_accept_v1.py',['real16','--branch',branch],0,8,16,40,after=[real])
    mixed=put(f'b19_{tag}_feedback_mixed_EC_gate_v1','b19_feedback_v1.py',['mixed_gate','--branch',branch],0,16,32,40,after=[accept])
    teacher=[];rest=[]
    for j in range(6):
        teacher.append(put(f'b19_{tag}_feedback_teacher_p{j:02d}_v1','b19_feedback_v1.py',
            ['pool','--branch',branch,'--subset','teacher','--pool',str(j),'--world','384'],16,144,384,90,after=[mixed],
            requirements=[(root/'acceptance/FEEDBACK_REAL16_V1.json','PASS_B19_OWN_FULL_FEEDBACK_REAL16')]))
    for j in range(12):
        rest.append(put(f'b19_{tag}_feedback_rest_p{j:02d}_v1','b19_feedback_v1.py',
            ['pool','--branch',branch,'--subset','rest','--pool',str(j),'--world','768'],16,144,384,100,after=[mixed]))
    teachers=put(f'b19_{tag}_teacher_collect_v1','b19_teacher_v1.py',['--branch',branch],0,16,64,50,after=teacher)
    A_real=put(f'b19_{tag}_A3_real16_v1','b19_train_job_v1.py',['train','--config',config,'--scope','real16','--steps','2'],16,96,384,60,after=[teachers])
    A_gate=put(f'b19_{tag}_A3_real16_accept_v1','b19_train_accept_v1.py',['--branch',branch,'--scope','real16'],0,8,16,40,after=[A_real])
    A=put(f'b19_{tag}_A3_formal_S20261027_v1','b19_train_job_v1.py',['train','--config',config],16,96,384,85,after=[A_gate],
         requirements=[(root/'acceptance/A3_REAL16_V1.json','PASS_B19_OWN_A3_REAL16')])
    Aok=put(f'b19_{tag}_A3_formal_accept_v1','b19_train_accept_v1.py',['--branch',branch],0,8,16,40,after=[A])
    pred=put(f'b19_{tag}_A3_prediction_S20261027_v1','b19_train_job_v1.py',['predict','--config',config],16,96,384,90,after=[Aok])
    merge=put(f'b19_{tag}_feedback_full_merge_v1','b19_feedback_v1.py',['merge','--branch',branch],0,32,128,50,after=teacher+rest)
    score=put(f'b19_{tag}_F_formal_S20261027_v1','b19_train_job_v1.py',['score','--config',config],16,64,256,100,after=[pred,merge])
    save(root/'resources/FEEDBACK_WORKFLOW_TASKS_V1.json',dict(status='SUBMITTED_B19_OWN_FULL_WORKFLOW',tasks=rows,
        training_seed=20261027,only_one_training_seed=True,teacher_feedback_scheduled_first=True))
    print('B19_FULL_REMAINING_WORKFLOW_SUBMITTED',branch,len(rows),score,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
