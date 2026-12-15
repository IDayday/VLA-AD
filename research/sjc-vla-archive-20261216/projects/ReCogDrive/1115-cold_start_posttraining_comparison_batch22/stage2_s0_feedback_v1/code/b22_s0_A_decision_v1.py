"""Check every A teacher and its unchanged recipe before any clean-G1 A reuse."""
from b21_common_v1 import *
import shutil,resource


def main():
    import numpy as np
    start=time.perf_counter();cpu=time.process_time();old=W/'1113-minimal_repair_workflow_cost_batch21'
    cfg=read(old/'configs/G1_FULL_REFERENCE.json');original=dict(cfg)
    feedback=ROOT/'REPAIR_S0/feedback/merged_v1/COMPLETE.json';new=read(feedback)
    assert new['only_TRAIN'] and new['noises']==1 and new['teacher_count']==32768
    prior=read(original['behavior_teacher']);a=np.load(new['teacher_final']['path']);b=np.load(prior['teacher_final']['path'])
    assert np.array_equal(a['indices'],b['indices']) and a['final_states'].shape==b['final_states'].shape==(32768,33,8,3)
    exact=np.array_equal(a['final_states'],b['final_states'])
    maximum=float(abs(a['final_states']-b['final_states']).max())
    assert original['course']=='DIRECT3' and original['seed']==20261027 and original['epochs']==4
    assert original['global_batch']==32 and original['teacher_count']==32768 and original['reset_optimizer_at']==[1,3]
    library=old/'G1_FULL_REFERENCE/library/v1/COMPLETE.json'
    assert new['source_library']==ref(library)
    cfg.update(name='B21_REPAIR_S0',display_name='B22-REPAIR-S0',scientific_batch=22,stage=2,
        workflow_root=str(ROOT/'REPAIR_S0/workflow_v1'),feedback=str(feedback),behavior_teacher=str(feedback))
    # Compatibility name keeps the unmodified native B21 launchers; all paths and
    # results are in this independent Batch22 stage. The displayed method is B22.
    if not exact:
        cfg.update(driver_conditions=str(ROOT/'shared_prefix/raw_v2/COMPLETE.json'),delta_path=new['delta_path'])
    path=ROOT/'configs/REPAIR_S0_V1.json';save(path,cfg)
    decision=dict(status='REUSE_CLEAN_G1_A_AND_PREVIEW' if exact else 'REQUIRES_NEW_NATIVE_A_COURSE',time=stamp(),
        teacher_count=32768,teacher_coordinates=32768*33*8*3,all_teacher_elements_exact=exact,maximum_teacher_difference=maximum,
        selected_recipe_unchanged=True,native_G_initialization=True,configuration=ref(path),new_feedback=ref(feedback),
        original_configuration=ref(old/'configs/G1_FULL_REFERENCE.json'),original_teacher=prior['teacher_final'],new_teacher=new['teacher_final'],
        A_training_condition_and_delta_cache_identical_if_reused=True,
        original_reused_cost_not_zero_or_newly_measured=True,CPU_seconds=time.process_time()-cpu)
    if exact:
        source=Path(original['workflow_root'])/'runs'/original['name']/'formal'
        course=read(source/'B21_COST_AND_COURSE_ACCEPTANCE.json')
        assert course['global_optimizer_updates']==4096 and course['valid_scene_exposures']==131072 and course['native_initialization']
        weights=read(source/'epoch4/COMPLETE.json')['weights'];assert sha(weights['path'])==weights['sha256']
        destination=Path(cfg['workflow_root'])/'runs'/cfg['name']/'formal/epoch4/weights.pt'
        destination.parent.mkdir(parents=True,exist_ok=True);assert not destination.exists();shutil.copyfile(weights['path'],destination)
        assert sha(destination)==weights['sha256']
        old_preview=Path(original['workflow_root'])/'predictions'/original['name']/'TRAIN_TUNE/COMPLETE.json'
        p=read(old_preview);assert p['scenes']==103288 and not p['engineering_only'] and p['weights']==weights
        assert sha(p['result']['path'])==p['result']['sha256']
        preview=Path(cfg['workflow_root'])/'predictions'/cfg['name']/'TRAIN_TUNE/COMPLETE.json'
        save(preview,dict(p,time=stamp(),weights=ref(destination),reuse_source=ref(old_preview),
            no_new_A_neural_calls_in_this_materialization=True,
            source_training_inputs_delta_weights_noise_and_query_protocol_unchanged=True,
            cost_is_original_measured_G1_reuse_not_new_execution=True))
        decision.update(A_weights=ref(destination),original_A_weights=weights,source_A_course=ref(source/'B21_COST_AND_COURSE_ACCEPTANCE.json'),
            A_preview=ref(preview),source_A_preview=ref(old_preview),
            original_driver_conditions=ref(original['driver_conditions']),original_delta_path=original['delta_path'])
        save(ROOT/'REPAIR_S0/workflow_v1/A_READY_V1.json',dict(status='READY_A_E4_BY_EXACT_CLEAN_G1_REUSE',time=stamp(),
            weights=ref(destination),preview=ref(preview),new_neural_execution=False,
            original_A_training_cost=ref(source/'B21_COST_AND_COURSE_ACCEPTANCE.json'),original_A_preview_cost=ref(old_preview)))
    decision.update(wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(ROOT/'acceptance/A_REUSE_DECISION_V1.json',decision)
    print('B22_S0_A_DECISION',decision['status'],maximum,flush=True)


if __name__=='__main__':main()
