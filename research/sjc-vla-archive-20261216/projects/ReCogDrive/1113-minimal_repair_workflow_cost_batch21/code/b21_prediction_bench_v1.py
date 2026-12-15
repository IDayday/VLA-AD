"""DSW2/3/4 A-only inference, identical 24 scenes, batch2, exact accepted-A reference."""
from b21_common_v1 import *
import subprocess


def main():
    import numpy as np
    folder=ROOT/'engineering/prediction_parallel_234_v1';folder.mkdir(parents=True,exist_ok=False)
    spec=read(REPRO/'METHOD_SPEC.json');cfg=dict(spec['config']);cfg.pop('engineering_recovery',None)
    cfg.update(name='B21_A_PREDICTION_DSW',workflow_root=str(folder/'workflow'))
    config=ROOT/'configs/A_PREDICTION_DSW_V1.json';save(config,cfg)
    ini=read(Path(spec['final']['scorer']['path']).parents[1]/'INITIALIZATION.json')
    proof=read(ini['behavior_prediction']['path']);reference=np.load(proof['result']['path']);lookup={int(i):j for j,i in enumerate(reference['indices'])}
    rows=[]
    for processes in [2,3,4]:
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b21_prediction_v1.py'),'pool','--config',str(config),
            '--population','TRAIN_TUNE','--weights',spec['final']['auxiliary']['path'],'--processes',str(processes),
            '--limit','24','--engineering','--dsw','--tag',f'p{processes}'],check=True)
        output=Path(cfg['workflow_root'])/'predictions'/cfg['name']/f'TRAIN_TUNE_p{processes}'
        actual=read(output/'COMPLETE.json');pack=np.load(actual['result']['path'])
        error=float(abs(pack['trajectories']-reference['trajectories'][[lookup[int(i)] for i in pack['indices']]]).max())
        assert error<2e-4,(processes,error)
        rows.append(dict(processes_per_GPU=processes,maximum_accepted_reference_trajectory_error=error,timing=actual))
        print('B21_A_PREDICTION_PARALLEL_DSW_PASS',processes,error,actual['steady_scenes_per_second'],flush=True)
    save(folder/'COMPLETE.json',dict(status='PASS_B21_A_ONLY_DSW_2_3_4_PARALLEL_AND_SAME_PROTOCOL',time=stamp(),rows=rows,
        selected_processes_per_GPU=max(rows,key=lambda row:row['timing']['steady_scenes_per_second'])['processes_per_GPU'],
        same_24_scenes=True,one_model_per_inference_process=True,no_training_process_stacking=True,
        not_a_raw_image_deployment_benchmark=True,actual16_gate_still_required=True,
        reference_weights_used_only_for_engineering=True))


if __name__=='__main__':main()
