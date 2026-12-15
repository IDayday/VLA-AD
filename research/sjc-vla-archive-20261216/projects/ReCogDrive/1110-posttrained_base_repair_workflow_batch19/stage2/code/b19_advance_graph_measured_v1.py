"""Remaining stage2 graphs, preserving the accepted initial/A64/A3/F kernels."""
from b19_common import *
from b19_queue_v1 import submit
import argparse

def graph(branch,phase):
    root=branch_root(branch);tag=branch.lower();rows=[]
    def put(suffix,script,args,gpu,cpu,mem,after=(),requirements=(),priority=None):
        ident='b19_s2_'+tag+'_'+suffix
        rows.append(submit(ident,ROOT/'code'/script,args,gpu,cpu,mem,priority if priority is not None else 120 if gpu else 99,after,requirements))
        return ident
    if phase=='A64':
        cases=read(root/'pairs/A64/CASES.json')['cases'];deps=[]
        if cases:
            dsw=root/'pairs/workers/A64/DSW_v2/rank000/COMPLETE.json'
            assert read(dsw)['steps']==4
            real=put('GT_A64_real16_v1','b19_pairs_v2.py',['pool','--branch',branch,'--phase','A64','--scope','real16','--world',16],16,96,256,
                requirements=[(dsw,'COMPLETE_B19_PAIR_WORKER')])
            gate=put('GT_A64_real16_accept_v1','b19_pair_accept_v1.py',['real16','--branch',branch,'--phase','A64'],0,8,24,after=[real])
            for j in range(6):
                deps.append(put(f'GT_A64_p{j:02d}_v1','b19_pairs_v2.py',['pool','--branch',branch,'--phase','A64','--scope','formal','--pool',j,'--world',96],16,96,256,
                    after=[gate],requirements=[(root/'acceptance/REAL16_A64_V1.json','PASS_B19_GT_REAL16_UPDATED_BASE')]))
            deps=[put('GT_A64_full_accept_v1','b19_pair_accept_v1.py',['full','--branch',branch,'--phase','A64'],0,8,24,after=deps)]
        else:
            save(root/'pairs/FULL_A64_ACCEPTANCE_V1.json',dict(status='PASS_B19_FULL_A64_GT',scenes=0,qualified=0,branch=branch,skipped='all initial pairs qualify'))
        put('library_build_v1','b19_library_v1.py',['all','--branch',branch],0,16,32,after=deps,
            requirements=[(root/'pairs/FULL_A64_ACCEPTANCE_V1.json','PASS_B19_FULL_A64_GT')])
    elif phase=='feedback':
        marker=root/'acceptance/FEEDBACK_DSW_V1.json';assert read(marker)['status']=='PASS_B19_OWN_FULL_FEEDBACK_DSW'
        config=str(ROOT/f'configs/{branch}_K32_L1_S20261027.json')
        real=put('feedback_real16_v1','b19_feedback_v1.py',['pool','--branch',branch,'--scope','real16'],16,144,384,
            requirements=[(marker,'PASS_B19_OWN_FULL_FEEDBACK_DSW')])
        accepted=put('feedback_real16_accept_v1','b19_feedback_accept_v1.py',['real16','--branch',branch],0,8,24,after=[real])
        mixed=put('feedback_mixed_EC_gate_v1','b19_feedback_v1.py',['mixed_gate','--branch',branch],0,16,32,after=[accepted])
        teacher=[];rest=[]
        for j in range(6):
            teacher.append(put(f'feedback_teacher_p{j:02d}_v1','b19_feedback_v1.py',['pool','--branch',branch,'--subset','teacher','--pool',j,'--world',384],
                16,144,384,after=[mixed],requirements=[(root/'acceptance/FEEDBACK_REAL16_V1.json','PASS_B19_OWN_FULL_FEEDBACK_REAL16')]))
        for j in range(12):
            rest.append(put(f'feedback_rest_p{j:02d}_v1','b19_feedback_v1.py',['pool','--branch',branch,'--subset','rest','--pool',j,'--world',768],
                16,144,384,after=[mixed],priority=140))
        teachers=put('teacher_collect_v1','b19_teacher_v1.py',['--branch',branch],0,16,64,after=teacher)
        ar=put('A3_real16_v1','b19_train_job_measured_v1.py',['train','--config',config,'--scope','real16','--steps',2],16,96,384,after=[teachers])
        ag=put('A3_real16_accept_v1','b19_train_accept_v1.py',['--branch',branch,'--scope','real16'],0,8,24,after=[ar])
        train=put('A3_formal_S20261027_v1','b19_train_job_measured_v1.py',['train','--config',config],16,96,384,after=[ag],
            requirements=[(root/'acceptance/A3_REAL16_V1.json','PASS_B19_OWN_A3_REAL16')])
        ta=put('A3_formal_accept_v1','b19_train_accept_v1.py',['--branch',branch],0,8,24,after=[train])
        prediction=put('A3_prediction_S20261027_v1','b19_train_job_measured_v1.py',['predict','--config',config],16,96,384,after=[ta])
        merged=put('feedback_full_merge_v1','b19_feedback_v1.py',['merge','--branch',branch],0,32,128,after=teacher+rest)
        put('behavior_readonly_diagnosis_v1','b19_prediction_diagnosis_v1.py',['--branch',branch],0,8,24,after=[prediction,merged])
        score=put('F_formal_S20261027_v1','b19_train_job_measured_v1.py',['score','--config',config],16,64,256,after=[prediction,merged])
        put('full_results_v1','b19_results_v1.py',['--branch',branch],0,8,32,after=[score])
    else:raise ValueError(phase)
    save(root/'resources'/f'{phase.upper()}_WORKFLOW_TASKS_V1.json',dict(status='SUBMITTED_B19_S2_'+phase.upper(),tasks=rows,time=stamp(),
        training_seed=20261027,one_training_seed=True,no_node_binding_or_preemption=True))
    print('B19_S2_GRAPH_SUBMITTED',branch,phase,len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);p.add_argument('--phase',required=True,choices=['A64','feedback']);a=p.parse_args();graph(a.branch,a.phase)
