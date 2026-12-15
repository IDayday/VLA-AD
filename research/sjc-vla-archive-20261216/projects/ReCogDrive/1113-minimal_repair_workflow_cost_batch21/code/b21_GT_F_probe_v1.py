"""Single DSW process, sequential actual GT-input backward and F supervision."""
from b21_native_setup_v1 import *
import argparse,math,resource

def gt_probe():
    native_setup('GT_DSW_probe')
    import torch,numpy as np
    from b13_v1_core import Data,make_model
    from b10_driver_teacher import sample_chain
    from r2_counterfactual import edited_value
    from b21_short_bench_v1 import benchmark
    from b21_flop_counter_v3 import CounterMode
    torch.set_num_threads(1);torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=core_config('B21_GT_DSW_PROBE');data=Data(cfg);index=int(data.ids[0])
    e={k:v.cuda() for k,v in data.batch([index]).items()}
    head=make_model(cfg).cuda().head.eval().requires_grad_(False)
    token=read(NV/'resources/DATA.json')['rows'][index]['token']
    target=torch.tensor(np.load(W/'1106-il_v2_core_ablations_batch16/stage2_native_posttraining_v1/cache/REAL_GT.npy',mmap_mode='r')[index].copy(),device='cuda')
    mask=e['mask'][0].bool();z=e['z'];aux=e['aux'];cap=.02
    radius=cap*z[0,mask].norm().item()/float(mask.sum())**.5
    delta=torch.nn.Parameter(torch.zeros(384,device='cuda'))
    box=torch.nn.ParameterDict(dict(delta=delta));opt=torch.optim.Adam([delta],lr=max(radius/384**.5*.25,1e-6))
    class View:
        prefix={'interface_post':z}
        def mask(self,block,group):return mask,True
    def loss_fn():
        edited,_=edited_value(View(),'interface_post','valid_mean',delta,cap)
        plan=sample_chain(head,edited,aux,token,noise=0)[1]
        scales=plan.new_tensor([40.,10.])
        return torch.nn.functional.smooth_l1_loss(plan[:,:2]/scales,target[:,:2]/scales)+.1*(1-torch.cos(plan[:,2]-target[:,2])).mean()
    def step():
        opt.zero_grad(set_to_none=True);loss=loss_fn();loss.backward();opt.step()
        with torch.no_grad():delta.mul_(torch.clamp(delta.new_tensor(radius)/delta.norm().clamp_min(1e-12),max=1.))
        return loss
    result=benchmark(box,opt,step,24,1,1,5)
    assert result['passes_2percent'],result['median_extra_fraction']
    opt.zero_grad(set_to_none=True)
    with torch._dynamo.config.patch(disable=True):
        with CounterMode() as f:loss=loss_fn()
        with CounterMode() as b:loss.backward()
        with CounterMode() as o:
            opt.step()
            with torch.no_grad():delta.mul_(torch.clamp(delta.new_tensor(radius)/delta.norm().clamp_min(1e-12),max=1.))
    assert delta.grad is not None and torch.isfinite(delta.grad).all() and delta.grad.norm()>0
    assert all(not p.requires_grad and p.grad is None for p in head.parameters())
    save(ROOT/'engineering/GT_DSW_PROFILE_V1.json',dict(status='PASS_B21_GT_NATIVE_INPUT_GRADIENT_AND_LOW_COUNTER_GATE',time=stamp(),
        index=index,token=token,cap=cap,updated_parameters=384,original_G_frozen=True,
        same_smooth_L1_heading_and_radius_as_archived_protocol=True,benchmark=result,
        phases=dict(forward=f.result(),backward=b.result(),optimizer=o.result()),
        gradient_norm=float(delta.grad.norm()),peak_GPU_GiB=torch.cuda.max_memory_allocated()/2**30,
        no_production_pairs_created=True,full_cpu_checkpoint_selection_not_part_of_timing_panel=True))
    print('B21_GT_DSW_COUNTER_PASS',result['median_extra_fraction'],flush=True)

def f_probe():
    native_setup('F_DSW_probe','drivor')
    import torch,numpy as np
    from b8s2_model_v1 import native_parts,KEYS
    from b21_short_bench_v1 import benchmark
    from b21_flop_counter_v3 import CounterMode
    torch.set_num_threads(1);torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    spec=read(REPRO/'METHOD_SPEC.json');cfg=core_config('B21_F_DSW_PROBE')
    reference=Path(spec['final']['scorer']['path']).parents[1]/'INITIALIZATION.json'
    initial=read(reference);prediction=read(initial['behavior_prediction']['path'])
    payload=np.load(prediction['result']['path']);ids=read(NV/'resources/DATA.json')['indices']['TRAIN'][:4]
    assert np.array_equal(payload['indices'],np.arange(115434))
    parts,_=native_parts();parts.cuda().eval().requires_grad_(False)
    attention=parts['attention'].requires_grad_(True);heads=parts['heads'].requires_grad_(True)
    joint=torch.nn.ModuleDict(dict(attention=attention,heads=heads))
    params=list(attention.parameters())+list(heads.parameters());assert sum(p.numel() for p in params)==5800966
    with torch.no_grad():xq=parts['position'](torch.tensor(payload['trajectories'][ids],device='cuda').flatten(2)).detach()
    scene=torch.tensor(np.array(np.load(W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1/scene.npy',mmap_mode='r')[ids,:16]),device='cuda')
    ego=torch.tensor(np.array(np.load(W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1/ego.npy',mmap_mode='r')[ids]),device='cuda')
    proof=read(cfg['feedback']);component=np.load(proof['arrays']['components'],mmap_mode='r');marginal=np.load(proof['arrays']['conditional_marginal'],mmap_mode='r')
    labels=torch.tensor(np.asarray(component[ids].mean(2),np.float32),device='cuda')
    truth=torch.tensor(np.asarray(marginal[ids].mean(2)/100,np.float32),device='cuda')
    left,right=torch.triu_indices(33,33,1,device='cuda');gap=truth[:,left]-truth[:,right]
    scale=max(1e-5,float(gap.abs().sum(1).mean()))
    opt=torch.optim.AdamW([dict(params=list(attention.parameters()),lr=1e-5),dict(params=list(heads.parameters()),lr=3e-5)],weight_decay=.0001)
    def loss_fn():
        h=joint['attention'](xq,scene)+ego
        logits=torch.stack([joint['heads'][k](h).squeeze(-1) for k in KEYS],-1)
        nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1)
        scores=10*nc+13*dac+6*ddc+torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.)
        bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels,reduction='none').mean((1,2))
        ranking=(torch.nn.functional.softplus(-(scores[:,left]-scores[:,right])*gap.sign())*gap.abs()).sum(1)/scale
        return (bce+ranking).mean()
    def step():
        opt.zero_grad(set_to_none=True);loss=loss_fn();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();return loss
    result=benchmark(joint,opt,step,256,4,33,0)
    assert result['passes_2percent'],result['median_extra_fraction']
    opt.zero_grad(set_to_none=True)
    with torch._dynamo.config.patch(disable=True):
        with CounterMode() as f:loss=loss_fn()
        with CounterMode() as b:loss.backward()
        with CounterMode() as o:torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
    save(ROOT/'engineering/F_DSW_PROFILE_V1.json',dict(status='PASS_B21_NATIVE_F_GRADIENT_AND_LOW_COUNTER_GATE',time=stamp(),
        indices=ids,updated_parameters=5800966,native_Nav1_initialization=True,no_trained_F_weights_loaded=True,
        historical_A_predictions_only_engineering_input_not_production_initialization=True,
        representative_ranking_scale_from_panel_only_not_formal_full_TRAIN_scale=scale,
        shapes=dict(query=list(xq.shape),scene=list(scene.shape),ego=list(ego.shape),labels=list(labels.shape)),
        benchmark=result,phases=dict(forward=f.result(),backward=b.result(),optimizer=o.result()),
        peak_GPU_GiB=torch.cuda.max_memory_allocated()/2**30))
    print('B21_F_DSW_COUNTER_PASS',result['median_extra_fraction'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['GT','F']);a=p.parse_args()
    {'GT':gt_probe,'F':f_probe}[a.mode]()
