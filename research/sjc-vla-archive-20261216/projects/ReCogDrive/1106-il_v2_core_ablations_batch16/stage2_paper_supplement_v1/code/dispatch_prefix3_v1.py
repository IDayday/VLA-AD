"""Original G3 material, matched native F, complete final-G5 policy grading."""
from pathlib import Path
import json
import subprocess
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
POOL='/mnt/workspace/compute-pool/bin/pool';GROUP='b16_s212_native_prefix3_v1'


def main():
    DSW=ROOT/'resources/S212_NATIVE_PREFIX_F_DSW_V1.json'
    assert read(DSW)['status']=='PASS_S212_NATIVE_PREFIX_F_DSW'
    cfg=ROOT/'configs/S212_G_PREFIX3.json';collector=ROOT/'code/native_prefix3_v2.py'
    codes=[collector,cfg,ROOT/'code/accept_matched_F_v2.py',B16/'code/score_ddp.py',
           B16/'resources/TRAIN_BUILD.json',B16/'frozen/feedback_v1/b16_cross_kv.py']
    def submit(tail,gpus,cpus,memory,priority,after,command):
        ident='b16_s212_'+tail+'_v1';receipt=ROOT/'resources/tasks'/(ident+'.json')
        if receipt.exists():return ident
        cmd=[POOL,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),
             '--cpus',str(cpus),'--mem-gb',str(memory),'--priority',str(priority),'--stall-seconds','1800']
        for parent in after:cmd+=['--after',parent]
        for code in codes:cmd+=['--code',str(code)]
        task=json.loads(subprocess.check_output(cmd+['--']+list(map(str,command)),text=True));save(receipt,task);return ident
    real=submit('prefix_real16',16,64,256,144,[],
                ['{python}','-u','-B',collector,'launch','--scope','real16'])
    full=submit('prefix_full',16,64,256,149,[real],
                ['{python}','-u','-B',collector,'launch','--scope','formal'])
    F=submit('matched_F',16,96,384,140,[full],
             ['{python}','-u','-B',B16/'code/score_launch_v2.py','--config',cfg])
    final=submit('independent_accept',0,8,128,128,[F],
                 ['{python}','-u','-B',ROOT/'code/accept_matched_F_v2.py',cfg])
    save(ROOT/'resources/S212_TASK_GRAPH_V1.json',dict(
        status='SUBMITTED_ORIGINAL_G_PREFIX3_MATCHED_F_COMPLETE_POLICY',group=GROUP,
        config=ref(cfg),DSW=ref(DSW),tasks=[real,full,F,final],
        no_original_G_training=True,no_A_used_or_trained=True,
        only_one_new_F_training_seed=20261027,source_final_G5_feedback_unchanged=True,
        F_actual16_architecture_and_initialization_reused_from_S201_engineering=True,
        each_formal_epoch_still_requires_16_rank_weight_equality=True))
    print('S212_NATIVE_PREFIX3_FULL_WORKFLOW_QUEUED',flush=True)


if __name__=='__main__':main()
