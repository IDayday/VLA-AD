"""Short DSW probes for frozen position setup and evaluation-only joint F."""
from b21_native_setup_v1 import *


def main():
    native_setup('F_setup_inference_short_probe','drivor')
    import torch,numpy as np
    from b8s2_model_v1 import native_parts,KEYS
    from b21_F_train_v2 import proxy
    from b21_flop_counter_v3 import CounterMode
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    parts,_=native_parts();parts.cuda().eval().requires_grad_(False)
    cfg=read(ROOT/'configs/F_DSW_INTEGRATION_V1.json');path=Path(cfg['workflow_root'])/'predictions'/cfg['name']/'TRAIN_TUNE/COMPLETE.json'
    pack=np.load(read(path)['result']['path']);ids=read(NV/'resources/DATA.json')['indices']['TRAIN'][:4];lookup={int(i):j for j,i in enumerate(pack['indices'])}
    raw=pack['trajectories'];summaries=torch.tensor(raw[[lookup[int(i)] for i in ids]],device='cuda')
    sceneproof=read(ROOT/'shared_prefix/scenes_v1/COMPLETE.json')
    scene=torch.tensor(np.asarray(np.load(sceneproof['scene'],mmap_mode='r')[ids]),device='cuda')
    ego=torch.tensor(np.asarray(np.load(sceneproof['ego'],mmap_mode='r')[ids]),device='cuda')
    def position():return parts['position'](summaries.flatten(2))
    def full():
        h=parts['attention'](position(),scene)+ego
        logits=torch.stack([parts['heads'][key](h).squeeze(-1) for key in KEYS],-1)
        return proxy(logits)
    with torch.no_grad():
        full();full();torch.cuda.synchronize()
        with torch._dynamo.config.patch(disable=True):
            with CounterMode() as setup:value=position()
            with CounterMode() as inference:scores=full()
    assert value.shape==(4,33,256) and scores.shape==(4,33) and torch.isfinite(scores).all()
    save(ROOT/'engineering/F_FROZEN_POSITION_AND_INFERENCE_FLOPS_V1.json',dict(status='PASS_B21_SHORT_FROZEN_POSITION_AND_JOINT_F_INFERENCE_COUNTS',
        time=stamp(),local_scenes=4,candidates=33,scene_tokens=16,
        frozen_position_forward=setup.result(),joint_F_including_position_and_proxy=inference.result(),
        formal_F_setup_replicates_all_TRAIN_position_features_on_each_rank=16,
        no_labels_or_training_updates_in_probe=True,no_formal_weights_or_outputs_changed=True,
        count_is_algorithmic_estimate_not_hardware_measurement=True,not_full_run_profiler=True))
    print('B21_F_SETUP_AND_JOINT_INFERENCE_FLOPS_READY',setup.result()['covered_FLOPs_including_estimates'],inference.result()['covered_FLOPs_including_estimates'],flush=True)


if __name__=='__main__':main()
