"""Actual16 A-summary inference gate; same accepted A and fixed noise, no model fitting."""
from b21_common_v1 import *
import subprocess


def main():
    import numpy as np
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==16
    assert read(ROOT/'engineering/prediction_parallel_234_v1/COMPLETE.json')['status']=='PASS_B21_A_ONLY_DSW_2_3_4_PARALLEL_AND_SAME_PROTOCOL'
    spec=read(REPRO/'METHOD_SPEC.json');config=ROOT/'configs/A_PREDICTION_DSW_V1.json';cfg=read(config)
    ini=read(Path(spec['final']['scorer']['path']).parents[1]/'INITIALIZATION.json')
    reference=np.load(read(ini['behavior_prediction']['path'])['result']['path']);lookup={int(i):j for j,i in enumerate(reference['indices'])};rows=[]
    for processes in [2,4]:
        tag=f'real16_p{processes}'
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b21_prediction_v1.py'),'pool','--config',str(config),
            '--population','TRAIN_TUNE','--weights',spec['final']['auxiliary']['path'],'--processes',str(processes),
            '--limit','1024','--engineering','--tag',tag],check=True)
        root=Path(cfg['workflow_root'])/'predictions'/cfg['name']/('TRAIN_TUNE_'+tag);timing=read(root/'COMPLETE.json')
        pack=np.load(timing['result']['path']);error=float(abs(pack['trajectories']-reference['trajectories'][[lookup[int(i)] for i in pack['indices']]]).max())
        assert error<2e-4 and timing['devices']==16 and timing['world']==16*processes
        projected=timing['wall_seconds']-timing['steady_wall_seconds']+103288/timing['steady_scenes_per_second']
        rows.append(dict(processes_per_GPU=processes,timing=timing,maximum_reference_trajectory_error=error,
            projected_full_TRAIN_TUNE_wall_seconds=projected,projection_not_a_full_run_measurement=True))
        print('B21_A_PREDICTION_ACTUAL16_PASS',processes,error,projected,flush=True)
    save(ROOT/'engineering/PREDICTION_REAL16_V1.json',dict(
        status='PASS_B21_A_ONLY_ACTUAL16_PREDICTION_AND_PARITY',time=stamp(),rows=rows,
        selected_processes_per_GPU=min(rows,key=lambda r:r['projected_full_TRAIN_TUNE_wall_seconds'])['processes_per_GPU'],
        actual_GPUs=16,selection_considers_initialization_and_steady_throughput=True,
        original_G_not_executed=True,no_training_process_stacking=True,not_raw_image_deployment_timing=True))


if __name__=='__main__':main()
