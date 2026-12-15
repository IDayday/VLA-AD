"""Real 16-card check then complete TUNE-selected per-execution F evaluation."""
from pathlib import Path
import argparse
import json
import subprocess
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];POOL='/mnt/workspace/compute-pool/bin/pool'
GROUP='b16_s2_declared_repeats_v1'


def main(path):
    cfg=read(path);assert cfg['S209_repeat'] and cfg['seed'] in [20261026,20261028];name=cfg['name'];dsw=ROOT/f'resources/{name}_DSW_GATE_V1.json'
    assert read(dsw)['status']=='PASS_S2_NOISE_MATCHED_F_DSW'
    query=read(ROOT/f'resources/QUERY_{cfg["query_source"]}_TASK_GRAPH_V1.json')
    worker=ROOT/'code/noise_matched_F_v1.py';accept=ROOT/'code/noise_F_accept_v1.py'
    codes=[worker,accept,ROOT/'code/s201_actual_matching_v1.py',Path(path)]
    def submit(tail,gpus,cpus,memory,priority,after,command):
        ident='b16_s2_'+name+'_'+tail+'_v1';receipt=ROOT/'resources/tasks'/(ident+'.json')
        if receipt.exists():assert read(receipt)['group']==GROUP;return ident
        cmd=[POOL,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),
             '--cpus',str(cpus),'--mem-gb',str(memory),'--priority',str(priority),'--stall-seconds','1200']
        for parent in after:cmd+=['--after',parent]
        for code in codes:cmd+=['--code',str(code)]
        task=json.loads(subprocess.check_output(cmd+['--']+list(map(str,command)),text=True));save(receipt,task);return ident
    real=submit('real16',16,96,384,248,[query['tasks'][0]],
                ['{python}','-u','-B',worker,'launch','--config',path,'--scope','real16','--steps','2'])
    gate=submit('real16_accept',0,8,32,240,[real],
                ['{python}','-u','-B',accept,'--config',path,'--scope','real16'])
    formal=submit('formal',16,96,384,250,[gate,query['tasks'][1]],
                  ['{python}','-u','-B',worker,'launch','--config',path])
    final=submit('independent_accept',0,8,128,240,[formal],
                 ['{python}','-u','-B',accept,'--config',path])
    save(ROOT/f'resources/{name}_TASK_GRAPH_V1.json',dict(
        status='SUBMITTED_S2_OWN_NOISE_F_FULL_WORKFLOW',group=GROUP,config=ref(path),
        DSW_gate=ref(dsw),tasks=[real,gate,formal,final],no_A_training=True,
        actual_current_noise_candidate_supervision=True,complete_TUNE_selects_epoch=True))
    print('OWN_NOISE_F_FOUR_TASKS_SUBMITTED',name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);main(p.parse_args().config)
