"""Post-budget terminal graph. TRAIN can proceed while TEST raw-layout gate runs."""
from b21_common_v1 import *
from b22_s0_submit_v2 import submit
import argparse

def main(mode):
    budget=ROOT/'BUDGET_REFERENCE_S0_V1.json';d=read(budget)
    assert d['no_TEST_read'] and d['budget_GPU_hours']>0
    cfg=ROOT/'configs/REPAIR_S0_V1.json';c=read(cfg);wf=Path(c['workflow_root'])
    frozen=wf/'F_FROZEN_SELECTION.json';assert read(frozen)['all_curves_complete']
    library=W/'1113-minimal_repair_workflow_cost_batch21/G1_FULL_REFERENCE/library/v1/COMPLETE.json'
    extra=[cfg,budget,frozen,library]
    if mode=='TRAIN':
        tasks=[]
        choices=submit('b22_s0_final_TRAIN_joint_F_choices_v1',
            ['{python}','-u','-B',ROOT/'code/b21_F_choices_v2.py','pool','--config',cfg,'--population','TRAIN'],
            cpus=96,mem=256,priority=-65,exclusive=True,extra_files=extra)
        selected=submit('b22_s0_final_TRAIN_selected_G5_five_noises_v1',
            ['{python}','-u','-B',ROOT/'code/b21_selected_G_policy_v2.py','pool','--config',cfg,
             '--population','TRAIN','--choices',wf/'F_choices/TRAIN/formal/COMPLETE.json',
             '--library',library,'--processes','4'],deps=[choices],cpus=160,priority=-64,exclusive=True,extra_files=extra)
        agg=submit('b22_s0_final_TRAIN_complete_policy_EC_v1',
            ['{python}','-u','-B',ROOT/'code/b22_s0_selected_policy_aggregate_v1.py','--config',cfg,
             '--population','TRAIN','--choices',wf/'F_choices/TRAIN/formal/COMPLETE.json','--workers','24'],
             deps=[selected],gpus=0,cpus=32,mem=128,priority=-64,extra_files=extra)
        tasks=[choices,selected,agg]
    else:
        dsw=ROOT/'engineering/FINAL_RAW_PREFIX_DSW_V1.json'
        assert read(dsw)['status'].startswith('PASS_')
        gate=submit('b22_s0_final_raw_prefix_actual16_gate_v2',
            ['{python}','-u','-B',ROOT/'code/b22_s0_final_raw_prefix16_v2.py'],
            cpus=128,priority=-70,exclusive=True,extra_files=extra+[dsw])
        raw=ROOT/'final_TEST/raw_v1/COMPLETE.json'
        prefix=submit('b22_s0_final_TEST_raw_images_prefix_v2',
            ['{python}','-u','-B',ROOT/'code/b22_s0_final_raw_prefix_v2.py','pool','--output',raw.parent,'--processes','4'],
            deps=[gate],cpus=160,priority=-68,exclusive=True,extra_files=extra+[dsw])
        aweights=wf/'runs/B21_REPAIR_S0/formal/epoch4/weights.pt'
        preview=submit('b22_s0_final_TEST_A_summaries_v1',
            ['{python}','-u','-B',ROOT/'code/b21_prediction_v1.py','pool','--config',cfg,'--population','TEST',
             '--weights',aweights,'--conditions',raw,'--processes','2'],
             deps=[prefix],cpus=128,priority=-67,exclusive=True,extra_files=extra)
        choices=submit('b22_s0_final_TEST_joint_F_choices_v1',
            ['{python}','-u','-B',ROOT/'code/b21_F_choices_v2.py','pool','--config',cfg,'--population','TEST',
             '--scene-prefix',raw,'--prediction',wf/'predictions/B21_REPAIR_S0/TEST/COMPLETE.json'],
             deps=[preview],cpus=96,mem=256,priority=-67,exclusive=True,extra_files=extra)
        selected=submit('b22_s0_final_TEST_selected_G5_five_noises_v1',
            ['{python}','-u','-B',ROOT/'code/b21_selected_G_policy_v2.py','pool','--config',cfg,'--population','TEST',
             '--choices',wf/'F_choices/TEST/formal/COMPLETE.json','--library',library,'--conditions',raw,'--processes','4'],
             deps=[choices],cpus=160,priority=-67,exclusive=True,extra_files=extra)
        agg=submit('b22_s0_final_TEST_complete_policy_EC_v1',
            ['{python}','-u','-B',ROOT/'code/b22_s0_selected_policy_aggregate_v1.py','--config',cfg,'--population','TEST',
             '--choices',wf/'F_choices/TEST/formal/COMPLETE.json','--workers','24'],
             deps=[selected],gpus=0,cpus=32,mem=128,priority=-68,extra_files=extra)
        tasks=[gate,prefix,preview,choices,selected,agg]
    save(ROOT/'resources'/('FINAL_'+mode+'_GRAPH_V1.json'),dict(time=stamp(),tasks=tasks,
        budget_frozen_before_terminal=ref(budget),F_freeze=ref(frozen),five_real_G_noises_per_scene=True,
        TRAIN_not_inferred_from_single_S0_feedback=True))
    print('B22_S0_FINAL_GRAPH_SUBMITTED',mode,tasks,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['TRAIN','TEST']);main(p.parse_args().mode)
