"""Exact reward/gradient parity before reducing repeated CPU simulations."""
from b22_common_v1 import *
import concurrent.futures,fcntl,multiprocessing

def compare(rank,reader,ids,outputs_path):
    import torch,numpy as np
    from b22_model_v2 import Model as Before,Reader
    from b22_model_v3 import Model as After
    from b22_v2_cpu_v1 import initialize
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    outputs=[]
    for label,cls in [('repeated_CPU_anchors',Before),('shared_CPU_anchors',After)]:
        with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
            model=cls(dict(kind='GRPO'),reader,pool);params=[p for p in model.parameters() if p.requires_grad]
            torch.manual_seed(SEED+777+rank);torch.cuda.manual_seed_all(SEED+777+rank)
            start=time.monotonic();model.prepare_context(ids,0,'exact_anchor_reuse_probe')
            loss=model(reader.batch(ids));loss.backward();torch.cuda.synchronize()
            gradient={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad and p.grad is not None}
            outputs.append(dict(label=label,loss=float(loss.detach()),rewards=model.details['rewards'],gradient=gradient,
                wall_seconds=time.monotonic()-start,CPU_seconds=model.details['reward_CPU_seconds']+model.context_statistics.get('shared_anchor_CPU_seconds',0.)))
            model.verify(full=True);del model,params;torch.cuda.empty_cache()
    a,b=outputs;assert a['rewards']==b['rewards'] and a['loss']==b['loss']
    maximum=max(float((a['gradient'][k]-b['gradient'][k]).abs().max()) for k in a['gradient']);assert maximum==0.
    save(outputs_path,dict(status='PASS_B22_IDENTICAL_REWARDS_LOSS_AND_GRADIENT_WITH_SHARED_CPU_ANCHORS',time=stamp(),rank=rank,physical_device=os.getenv('B22_PHYSICAL_DEVICE'),
        maximum_parameter_gradient_difference=maximum,rows=[{k:v for k,v in r.items() if k!='gradient'} for r in outputs],
        unchanged_native_GPU_graph_and_sampler=True,not_formal16_throughput=True))
    print('B22_SHARED_CPU_ANCHOR_EXACT_GRADIENT_PARITY',maximum,flush=True)


def worker(rank):
    setup('CPU_anchor_reuse_actual16/'+str(rank))
    from b22_model_v1 import Reader
    reader=Reader('B22-GRPO-NAT');ids=reader.meta['indices']['TRAIN'][rank:rank+1]
    compare(rank,reader,ids,ROOT/'engineering/CPU_anchor_reuse_real16_v1'/f'rank{rank:02d}.json')

def pool():
    import subprocess
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=ROOT/'resources/anchor_reuse_real16_v1';folder.mkdir(parents=True,exist_ok=False);children=[]
    try:
        for rank,device in enumerate(devices):
            log=(folder/f'rank{rank:02d}.log').open('x')
            child=subprocess.Popen([sys.executable,'-u','-B',__file__,'worker','--rank',str(rank)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,B22_PHYSICAL_DEVICE=device),stdout=log,stderr=subprocess.STDOUT)
            children.append((child,log))
        for child,_ in children:assert child.wait()==0,child.returncode
        rows=[read(ROOT/'engineering/CPU_anchor_reuse_real16_v1'/f'rank{rank:02d}.json') for rank in range(16)]
        assert len({r['physical_device'] for r in rows})==16
        assert max(r['maximum_parameter_gradient_difference'] for r in rows)==0.
        save(ROOT/'acceptance/SHARED_CPU_ANCHORS_REAL16_V1.json',dict(status='PASS_B22_SHARED_CPU_ANCHORS_ACTUAL16_EXACT_GRADIENT_PARITY',time=stamp(),rows=rows,actual_devices=16,scientific_loss_sampler_and_GPU_graph_unchanged=True))
    finally:
        for child,_ in children:
            if child.poll() is None:child.terminate()
        for child,log in children:
            try:child.wait(timeout=60)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            log.close()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool']);p.add_argument('--rank',type=int,default=0);a=p.parse_args()
    worker(a.rank) if a.action=='worker' else pool()
