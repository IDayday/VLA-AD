"""DSW 2/3/4-process comparison on identical real candidates, official labels and inputs."""
from b21_common_v1 import *
import subprocess

def audit(scope,scenes=6):
    import numpy as np
    physical=read(ROOT/'engineering/FEEDBACK_PHYSICAL_REFERENCE_V1.json');manifest=read(physical['cases']['path']);ids=manifest['teacher32'][:scenes]
    spec=read(REPRO/'METHOD_SPEC.json');reference=read(spec['config']['feedback']);teacher=np.load(reference['teacher_final']['path']);lookup={int(i):j for j,i in enumerate(teacher['indices'])}
    errors={k:0. for k in ['delta','trajectories','components','terms','conditional_own','conditional_marginal','teacher_final']}
    base=ROOT/'G1_FULL_REFERENCE/feedback/v1/K32'/scope
    for index in ids:
        token=manifest['cases'][index]['token'];proof=read(base/'cases'/token/'COMPLETE.json');pack=np.load(proof['arrays']['path'])
        for key in errors:
            if key=='teacher_final':expected=teacher['final_states'][lookup[int(index)]]
            else:expected=np.load(reference['arrays'][key],mmap_mode='r')[index]
            error=float(abs(pack[key][0]-expected).max());errors[key]=max(errors[key],error)
            assert error==0.,(scope,index,key,error)
    return dict(scenes=scenes,indices=ids,errors=errors,all_native_outputs_and_official_feedback_exact=True)

def main():
    folder=ROOT/'engineering/feedback_parallel_234_v1';folder.mkdir(parents=True,exist_ok=False)
    rows=[]
    for processes in [2,3,4]:
        scope=f'panel_p{processes}';base=ROOT/'G1_FULL_REFERENCE/feedback/v1/K32'/scope
        timing=base/f'launches/DSW_{scope}/COMPLETE.json'
        if processes==2:
            # Already launched by the same execution thread; never duplicate it.
            while not timing.exists():time.sleep(2)
        else:
            subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b21_feedback_pool_v1.py'),
                '--library',str(ROOT/'engineering/G1_library_math_gate_v1/COMPLETE.json'),
                '--physical',str(ROOT/'engineering/FEEDBACK_PHYSICAL_REFERENCE_V1.json'),
                '--scope',scope,'--processes',str(processes),'--dsw'],check=True)
        proof=read(timing);check=audit(scope)
        row=dict(processes_per_GPU=processes,timing=proof,correctness=check)
        rows.append(row);save(folder/f'p{processes}.json',row)
        print('B21_FEEDBACK_PARALLEL_DSW_PASS',processes,proof['steady_scenes_per_second'],flush=True)
    best=max(rows,key=lambda r:r['timing']['steady_scenes_per_second'])['processes_per_GPU']
    save(folder/'COMPLETE.json',dict(status='PASS_B21_DSW_2_3_4_FEEDBACK_PROCESSES_EXACT_PROTOCOL',time=stamp(),rows=rows,
        selected_DSW_processes=best,all_use_same_six_TRAIN_scenes=True,scenes_not_independent_training_examples=True,
        original_G_frozen=True,not_training_process_concurrency=True,not_raw_image_deployment_latency=True,
        steady_interval_after_GPU_warmup_but_includes_CPU_scorer_startup=True,
        memory_observed_device_peak_not_sum_of_process_peaks=True,need_actual16_confirmation=True))
    print('B21_FEEDBACK_DSW_SELECTED',best,flush=True)

if __name__=='__main__':main()
