"""Use only a concurrency setting that passed independent actual-16 parity."""
from cpt_common_v1 import *
import argparse

def main(a):
    from cpt_eval_parallel_v1 import pool
    cfg=read(ROOT/'configs'/(a.experiment+'.json'))
    proof=read(ROOT/'engineering/evaluation_parallel_true16_v1/COMPLETE.json')
    assert proof['status']=='PASS_CPT_TRUE16_EVALUATION_CONCURRENCY_AND_STRICT_PARITY'
    kind='S248' if cfg['kind']=='SFT' else 'S249'
    a.processes=int(proof['selected_per_kind'][kind]);assert a.processes in [2,3,4]
    a.scope='formal';a.rank=0;a.world=16*a.processes;a.case_limit=0
    a.go='';a.dsw=False;a.training_scope='';a.limit=0
    pool(a)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True)
    p.add_argument('--update',type=int,required=True);p.add_argument('--population',required=True)
    main(p.parse_args())
