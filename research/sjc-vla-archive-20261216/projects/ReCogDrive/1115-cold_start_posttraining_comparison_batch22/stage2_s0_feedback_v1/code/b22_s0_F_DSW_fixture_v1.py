"""Native trainable scorer, real new S0 labels, actual DSW updates; not a model result."""
from b21_native_setup_v1 import *


def main():
    native_setup('S0_F_real_label_fixture','drivor')
    import torch,numpy as np
    from b8s2_model_v1 import native_parts,KEYS
    from b21_F_train_v2 import proxy,digest
    torch.set_num_threads(1);torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    old=W/'1113-minimal_repair_workflow_cost_batch21'
    physical=read(ROOT/'configs/PHYSICAL_S0_DSW_V1.json');cases=read(physical['cases']['path'])
    i=cases['teacher32'][0];token=cases['cases'][i]['token']
    feedback=read(ROOT/'REPAIR_S0/feedback/v1/K32/DSW/cases'/token/'COMPLETE.json');f=np.load(feedback['arrays']['path'])
    assert f['components'].shape==(1,33,1,6)
    p=read(old/'G1_FULL_REFERENCE/workflow_v1/predictions/B21_G1_FULL_REFERENCE/TRAIN_TUNE/COMPLETE.json')
    z=np.load(p['result']['path']);where=np.flatnonzero(z['indices']==i);assert len(where)==1
    preview=z['trajectories'][where]
    scenes=read(old/'shared_prefix/scenes_v1/COMPLETE.json')
    scene=torch.tensor(np.asarray(np.load(scenes['scene'],mmap_mode='r')[[i]]),device='cuda')
    ego=torch.tensor(np.asarray(np.load(scenes['ego'],mmap_mode='r')[[i]]),device='cuda')
    parts,_=native_parts();parts.cuda().eval().requires_grad_(False)
    parts['attention'].requires_grad_(True);parts['heads'].requires_grad_(True)
    frozen={k:digest(parts[k]) for k in ['position','ego']}
    parameters=list(parts['attention'].parameters())+list(parts['heads'].parameters())
    assert sum(p.numel() for p in parameters)==5800966
    with torch.no_grad():q=parts['position'](torch.tensor(preview,device='cuda').flatten(2)).detach()
    target=torch.tensor(f['components'][0].mean(1),dtype=torch.float32,device='cuda')[None]
    truth=torch.tensor(f['conditional_marginal'][0].mean(1)/100,dtype=torch.float32,device='cuda')[None]
    left,right=torch.triu_indices(33,33,1,device='cuda')
    gap=truth[:,left]-truth[:,right];scale=max(1e-5,float(gap.abs().sum(1).mean()))
    optimizer=torch.optim.AdamW([dict(params=list(parts['attention'].parameters()),lr=1e-5),
        dict(params=list(parts['heads'].parameters()),lr=3e-5)],weight_decay=1e-4)
    steps=[];begin=time.perf_counter()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True);h=parts['attention'](q,scene)+ego
        logits=torch.stack([parts['heads'][key](h).squeeze(-1) for key in KEYS],-1);scores=proxy(logits)
        bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none').mean((1,2))
        ranking=(torch.nn.functional.softplus(-(scores[:,left]-scores[:,right])*gap.sign())*gap.abs()).sum(1)/scale
        loss=(bce+ranking).mean();loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        assert torch.isfinite(loss) and torch.isfinite(norm) and norm>0
        optimizer.step();steps.append(dict(step=step+1,loss=float(loss),gradient=float(norm)))
    assert frozen=={k:digest(parts[k]) for k in frozen}
    save(ROOT/'engineering/F_DSW_NATIVE_S0_LOSS_V1.json',dict(status='PASS_B22_S0_NATIVE_SCORER_REAL_LABELS_AND_UPDATES',
        time=stamp(),actual_devices=1,actual_optimizer_updates=2,updated_parameters=5800966,
        scene_index=i,candidates=33,label_noise_axis=1,steps=steps,
        actual_new_S0_feedback=ref(ROOT/'REPAIR_S0/feedback/v1/K32/DSW/cases'/token/'COMPLETE.json'),
        original_position_and_ego_frozen=True,whole_TRAIN_normalizer_still_recomputed_in_formal_training=True,
        only_small_panel_engineering_not_a_training_result=True,wall_seconds=time.perf_counter()-begin,
        peak_single_GPU_allocated_bytes=torch.cuda.max_memory_allocated()))
    print('B22_S0_F_DSW_NATIVE_LOSS_AND_UPDATES_PASS',steps,flush=True)


if __name__=='__main__':main()
