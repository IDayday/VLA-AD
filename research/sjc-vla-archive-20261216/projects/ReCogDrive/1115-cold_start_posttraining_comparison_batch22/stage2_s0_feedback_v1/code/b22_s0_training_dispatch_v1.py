"""Queue matched F/TUNE only when full A identity has been settled. No TEST here."""
from b21_common_v1 import *
from b22_s0_submit_v2 import submit


def advance(event):
    decision=ROOT/'acceptance/A_REUSE_DECISION_V1.json'
    if not decision.exists():return
    d=read(decision);ready=ROOT/'REPAIR_S0/workflow_v1/A_READY_V1.json'
    if not ready.exists():
        marker=ROOT/'resources/NEEDS_NATIVE_A_DSW_AND_COURSE_V1.json'
        if not marker.exists():
            save(marker,dict(time=stamp(),decision=ref(decision),no_A_reuse_without_exact_identity=True))
            event('B22_S0_NATIVE_A_TRAINING_REQUIRED',ref(marker))
        return
    graph=ROOT/'resources/MATCHED_F_AND_FULL_TUNE_GRAPH_V1.json'
    if graph.exists():return
    assert read(ROOT/'engineering/F_DSW_NATIVE_S0_LOSS_V1.json')['status']=='PASS_B22_S0_NATIVE_SCORER_REAL_LABELS_AND_UPDATES'
    cfg=ROOT/'configs/REPAIR_S0_V1.json';c=read(cfg);workflow=Path(c['workflow_root'])
    library=W/'1113-minimal_repair_workflow_cost_batch21/G1_FULL_REFERENCE/library/v1/COMPLETE.json'
    extra=[cfg,decision,ready,library]
    gate=submit('b22_s0_F_native_actual16_eight_updates_v1',
        ['{python}','-u','-B',ROOT/'code/b21_F_job_v2.py','--config',cfg,'--scope','real16_s0','--steps','2'],
        deps=['b22_s0_A_complete_teacher_identity_and_recipe_v1','b22_s0_front_scene_pack_v1'],
        cpus=128,priority=-70,exclusive=True,extra_files=extra)
    training=submit('b22_s0_F_matched_four_epochs_v1',
        ['{python}','-u','-B',ROOT/'code/b21_F_job_v2.py','--config',cfg,'--scope','formal'],
        deps=[gate],cpus=128,priority=-60,exclusive=True,extra_files=extra)
    choices=submit('b22_s0_F_E0_E4_TUNE_joint_choices_v1',
        ['{python}','-u','-B',ROOT/'code/b21_F_choices_v2.py','pool','--config',cfg,'--population','TUNE'],
        deps=[training],cpus=96,mem=256,priority=-60,exclusive=True,extra_files=extra)
    choice_path=workflow/'F_choices/TUNE/formal/COMPLETE.json'
    selected=submit('b22_s0_F_E0_E4_TUNE_selected_original_G5_v1',
        ['{python}','-u','-B',ROOT/'code/b21_selected_G_policy_v2.py','pool','--config',cfg,'--population','TUNE',
         '--choices',choice_path,'--library',library,'--processes','4'],deps=[choices],
        cpus=160,priority=-60,exclusive=True,extra_files=extra)
    aggregate=submit('b22_s0_F_E0_E4_TUNE_complete_policy_EC_v1',
        ['{python}','-u','-B',ROOT/'code/b22_s0_selected_policy_aggregate_v1.py','--config',cfg,
         '--population','TUNE','--choices',choice_path,'--workers','24'],deps=[selected],
        gpus=0,cpus=32,mem=128,priority=-61,extra_files=extra)
    freeze=submit('b22_s0_F_freeze_by_complete_TUNE_v1',
        ['{python}','-u','-B',ROOT/'code/b21_F_freeze_v1.py','--config',cfg],deps=[aggregate],
        gpus=0,cpus=4,mem=8,priority=-63,extra_files=extra)
    save(graph,dict(time=stamp(),A_ready=ref(ready),configuration=ref(cfg),
        F_actual16_gate=gate,F_full_training=training,F_all_TUNE_choices=choices,
        TUNE_original_G5=selected,TUNE_complete_EC=aggregate,TUNE_freeze=freeze,
        no_TEST_in_this_graph=True,budget_cost_must_be_frozen_before_new_TEST=True,
        F_from_public_Nav1_not_old_trained_F=True,only_TRAIN_S0_labels=True))
    event('B22_S0_MATCHED_F_AND_COMPLETE_TUNE_SUBMITTED',ref(graph))


if __name__=='__main__':
    advance(lambda kind,data:print(kind,data,flush=True))
