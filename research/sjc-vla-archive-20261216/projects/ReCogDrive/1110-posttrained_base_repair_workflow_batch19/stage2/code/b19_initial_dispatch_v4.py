"""Own source-dependent cache and initial GT graph; all formal compute uses the pool."""
from b19_common import *
from b19_queue_v1 import submit
import argparse

def main(branch):
    root=branch_root(branch);tag=branch.lower();rows=[]
    assert read(ROOT/'acceptance/FAST_LANGUAGE_INPUT_DSW_V1.json')['status']=='PASS_DSW_FAST_EXACT_LANGUAGE_INPUT_READER'
    assert read(ROOT/'acceptance/FULL_LANGUAGE_MATERIALIZATION_DSW_V1.json')['status']=='PASS_DSW_EXACT_FULL_LANGUAGE_MASTER_MATERIALIZATION'
    assert read(root/'acceptance/DSW_ACTOR_PROJECTOR_AND_V2_V1.json')['status']=='PASS_B19_UPDATED_BASE_DSW_CHAIN_GRADIENT_OWN_NEIGHBOR_V2'
    def put(suffix,script,args,gpu,cpu,mem,after=(),requirements=(),priority=None):
        ident='b19_s2_'+tag+'_'+suffix
        rows.append(submit(ident,ROOT/'code'/script,args,gpu,cpu,mem,priority if priority is not None else 120 if gpu else 99,after,requirements))
        return ident
    cache=put('post_real16_v1','b19_cache_v4.py',['pool','--branch',branch,'--scope','real16','--world',32,'--workers-per-gpu',2],16,80,512,
        requirements=[(root/'acceptance/DSW_ACTOR_PROJECTOR_AND_V2_V1.json','PASS_B19_UPDATED_BASE_DSW_CHAIN_GRADIENT_OWN_NEIGHBOR_V2')])
    merged=put('post_real16_merge_v1','b19_cache_v4.py',['merge','--branch',branch,'--scope','real16','--world',32],0,8,16,after=[cache])
    gate=put('post_real16_accept_v1','b19_cache_accept_v1.py',['--branch',branch],0,8,24,after=[merged])
    parts=[]
    for j in range(4):
        parts.append(put(f'post_formal_p{j:02d}_v1','b19_cache_v4.py',['pool','--branch',branch,'--scope','formal','--world',128,'--pool',j,'--workers-per-gpu',2],
            16,80,512,after=[gate],requirements=[(root/'acceptance/LANGUAGE_POST384_REAL16_V1.json','PASS_B19_S2_LANGUAGE_POST384_ACTUAL16')]))
    full=put('post_full_merge_v1','b19_cache_v4.py',['merge','--branch',branch,'--scope','formal','--world',128],0,12,32,after=parts)
    profile=ROOT/'acceptance/GT_CONCURRENCY_DSW_V1.json'
    own_dsw=root/'pairs/workers/initial/DSW_PACK4_v1/rank000/COMPLETE.json'
    assert read(profile)['status']=='PASS_DSW1_2_4_INDEPENDENT_LATENT_GT_EXACT'
    assert read(own_dsw)['steps']==4
    real=put('GT_initial_real16_pack4_v1','b19_pairs_v3.py',['pool','--branch',branch,'--scope','real16_pack4_v1','--phase','initial','--world',64,'--workers-per-gpu',4],16,144,384,after=[full],requirements=[(profile,'PASS_DSW1_2_4_INDEPENDENT_LATENT_GT_EXACT'),(own_dsw,'COMPLETE_B19_PAIR_WORKER')])
    actual=put('GT_initial_real16_pack4_accept_v1','b19_pair_pack_accept_v1.py',['--branch',branch,'--phase','initial'],0,8,24,after=[real])
    ids=[]
    for j in range(6):
        ids.append(put(f'GT_initial_p{j:02d}_pack4_v1','b19_pairs_v3.py',['pool','--branch',branch,'--scope','formal','--phase','initial','--world',384,'--pool',j,'--workers-per-gpu',4],16,144,384,after=[actual],requirements=[(root/'acceptance/REAL16_initial_PACK4_V1.json','PASS_B19_GT_REAL16_UPDATED_BASE_PACK4')]))
    put('GT_initial_full_accept_v1','b19_pair_accept_v1.py',['full','--branch',branch,'--phase','initial'],0,8,24,after=ids)
    put('feedback_manifest_v1','b19_data_v1.py',['--branch',branch],0,8,32)
    save(root/'resources/INITIAL_WORKFLOW_TASKS_V1.json',dict(status='SUBMITTED_B19_S2_POSTCACHE_AND_INITIAL_GT',tasks=rows,time=stamp(),
        higher_priority_batch16_not_preempted=True,own_GPU_priority=120,own_CPU_priority=99,GT_workers_per_GPU=4,GT_formal_world=384,GT_unchanged_24_steps_and_frozen_Base=True))
    print('B19_S2_INITIAL_GRAPH_SUBMITTED',branch,len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
