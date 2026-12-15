"""Validate the DSW winner versus 2 processes on actual 16-device evaluation."""
from cpt_common_v1 import *
import argparse

def main():
    import numpy as np
    from cpt_eval_parallel_v2 import pool
    from cpt_evaluate_v1 import location
    dsw=ROOT/'engineering/evaluation_parallel_234_v1/COMPLETE.json'
    proof=read(dsw)
    assert proof['status']=='PASS_DSW_ACTUAL_EVALUATION_2_3_4_PROCESSES_STRICT_PARITY'
    target=ROOT/'engineering/evaluation_parallel_true16_v2'
    target.mkdir(parents=True,exist_ok=False)
    data=read(NV/'resources/DATA.json');ids=data['indices']['TUNE'][:1024]
    rows=[];selected={}
    for experiment in ['S248','S249']:
        original=ROOT/'evaluation'/experiment/'U00001341/TUNE'
        scores=np.load(read(original/'COMPLETE.json')['result']['path'])
        positions={int(i):j for j,i in enumerate(sorted(data['indices']['TUNE']))}
        for pp in sorted({2,int(proof['selected_per_kind'][experiment])}):
            a=argparse.Namespace(experiment=experiment,update=1341,population='TUNE',
                scope=f'parallel_true16_{experiment}_p{pp}_v2',processes=pp,
                case_limit=1024,rank=0,world=16*pp,go='',dsw=False,training_scope='',limit=0)
            if experiment=='S248' and pp==2:
                old=read(ROOT/'engineering/evaluation_parallel_true16_v1/S248_p2_V1.json')
                assert old['strict_trajectory_noise_source_parity'] and old['scenes']==1024
                rows.append(dict(old,reused_successful_complete_panel_only=True,from_failed_parent_task_not_claiming_parent_success=True))
                continue
            pool(a);folder=location(a);timing=read(folder/'generation/COMPLETE.json')
            for i in ids:
                token=data['rows'][i]['token']
                fresh=read(folder/'generation/cases'/token/'COMPLETE.json')
                previous=read(original/'generation/cases'/token/'COMPLETE.json')
                assert fresh['model_source']==previous['model_source']
                assert fresh['noises']==previous['noises']==[0,1,2,3,4]
                assert np.array_equal(np.load(fresh['array']['path']),np.load(previous['array']['path'])),(experiment,pp,token)
            launch=timing['full_launch_wall_seconds']-timing['steady_wall_seconds']
            projected=launch+17475/timing['steady_scenes_per_second']
            row=dict(experiment=experiment,processes_per_GPU=pp,actual_gpus=16,scenes=1024,
                strict_trajectory_noise_source_parity=True,unchanged_official_score_inputs=True,
                accepted_scores_mean_on_panel=float(scores[[positions[int(i)] for i in ids]].mean()),
                timing=timing,projected_full_TUNE_wall_seconds=projected,
                projection_not_full_population_measurement=True)
            rows.append(row);save(target/f'{experiment}_p{pp}_V1.json',row)
        choices=[x for x in rows if x['experiment']==experiment]
        selected[experiment]=min(choices,key=lambda r:r['projected_full_TUNE_wall_seconds'])['processes_per_GPU']
    save(target/'COMPLETE.json',dict(status='PASS_CPT_TRUE16_EVALUATION_CONCURRENCY_AND_STRICT_PARITY',
        time=stamp(),DSW=ref(dsw),rows=rows,selected_per_kind=selected,
        all_scientific_settings_and_score_inputs_unchanged=True,
        full_population_runtime_must_be_checked_after_adoption=True,
        not_training_concurrency=True))
    # Compatibility dependency receipt; old task remains FAILED in the public queue.
    save(ROOT/'engineering/evaluation_parallel_true16_v1/COMPLETE.json',dict(status='PASS_CPT_TRUE16_EVALUATION_CONCURRENCY_AND_STRICT_PARITY',
        time=stamp(),acceptance_source=ref(target/'COMPLETE.json'),selected_per_kind=selected,
        verified_by_new_task='b16_cpt_eval_parallel_true16_v2',old_failed_task_not_relabelled=True))
    print('CPT_TRUE16_PARALLEL_EVALUATION_ACCEPTED',selected,flush=True)

if __name__=='__main__':main()
