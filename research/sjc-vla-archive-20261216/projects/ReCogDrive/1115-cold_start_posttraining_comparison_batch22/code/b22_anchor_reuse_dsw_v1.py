"""Exact reward/gradient parity before reducing repeated CPU simulations."""
from b22_common_v1 import *
import concurrent.futures,fcntl,multiprocessing

def main():
    setup('CPU_anchor_reuse_DSW')
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    import torch,numpy as np
    from b22_model_v2 import Model as Before,Reader
    from b22_model_v3 import Model as After
    from b22_v2_cpu_v1 import initialize
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    reader=Reader('B22-GRPO-NAT',engineering=ROOT/'engineering/training_inputs_v1/COMPLETE.json');ids=[2];outputs=[]
    for label,cls in [('repeated_CPU_anchors',Before),('shared_CPU_anchors',After)]:
        with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
            model=cls(dict(kind='GRPO'),reader,pool);params=[p for p in model.parameters() if p.requires_grad]
            torch.manual_seed(SEED+777);torch.cuda.manual_seed_all(SEED+777)
            start=time.monotonic();model.prepare_context(ids,0,'exact_anchor_reuse_probe')
            loss=model(reader.batch(ids));loss.backward();torch.cuda.synchronize()
            gradient={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad and p.grad is not None}
            outputs.append(dict(label=label,loss=float(loss.detach()),rewards=model.details['rewards'],gradient=gradient,
                wall_seconds=time.monotonic()-start,CPU_seconds=model.details['reward_CPU_seconds']+model.context_statistics.get('shared_anchor_CPU_seconds',0.)))
            model.verify(full=True);del model,params;torch.cuda.empty_cache()
    a,b=outputs;assert a['rewards']==b['rewards'] and a['loss']==b['loss']
    maximum=max(float((a['gradient'][k]-b['gradient'][k]).abs().max()) for k in a['gradient']);assert maximum==0.
    save(ROOT/'acceptance/SHARED_CPU_ANCHORS_DSW_V1.json',dict(status='PASS_B22_IDENTICAL_REWARDS_LOSS_AND_GRADIENT_WITH_SHARED_CPU_ANCHORS',time=stamp(),
        maximum_parameter_gradient_difference=maximum,rows=[{k:v for k,v in r.items() if k!='gradient'} for r in outputs],
        unchanged_native_GPU_graph_and_sampler=True,not_formal16_throughput=True))
    print('B22_SHARED_CPU_ANCHOR_EXACT_GRADIENT_PARITY',maximum,flush=True)

if __name__=='__main__':main()
