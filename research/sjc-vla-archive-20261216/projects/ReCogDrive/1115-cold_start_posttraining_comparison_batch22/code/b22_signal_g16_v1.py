"""Actual sixteen-device independent policy/reference gradient audit, no updates."""
from b22_common_v1 import *
import argparse,concurrent.futures,multiprocessing,subprocess

def worker(rank):
    setup('signal_real16/'+str(rank))
    import torch
    from b22_model_v2 import Model,Reader
    from b22_v2_cpu_v1 import initialize
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.manual_seed(SEED+rank)
    reader=Reader('B22-GRPO-NAT');ids=reader.meta['indices']['TRAIN'][rank:rank+1]
    with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        model=Model(dict(kind='GRPO'),reader,pool);params=[p for p in model.parameters() if p.requires_grad]
        model.prepare_context(ids,0,'independent_real16_branch_probe');loss=model(reader.batch(ids))
        policy=torch.autograd.grad(model.last_losses['policy'],params,retain_graph=True,allow_unused=True)
        reference=torch.autograd.grad(model.last_losses['reference_BC'],params,allow_unused=True)
        norm=lambda values:float(torch.sqrt(sum(v.detach().float().square().sum() for v in values if v is not None)))
        pnorm,bnorm=norm(policy),norm(reference);model.verify(full=True)
        if model.details['zero_variance_group_fraction']==1.:assert pnorm==0.
        save(ROOT/'engineering/signal_real16_v1'/f'rank{rank:02d}.json',dict(status='PASS_B22_REAL16_BRANCH_PROBE_RANK',time=stamp(),rank=rank,
            physical_device=os.getenv('B22_PHYSICAL_DEVICE'),policy_parameter_gradient_norm=pnorm,reference_parameter_gradient_norm=bnorm,
            details=model.details,updates=0,engineering_only=True,frozen_reference_unchanged=True))

def pool():
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=ROOT/'resources/signal_real16_v1';folder.mkdir(parents=True,exist_ok=False);children=[]
    try:
        for rank,device in enumerate(devices):
            log=(folder/f'rank{rank:02d}.log').open('x')
            child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--rank',str(rank)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,B22_PHYSICAL_DEVICE=device),stdout=log,stderr=subprocess.STDOUT)
            children.append((child,log))
        for child,_ in children:assert child.wait()==0,child.returncode
        rows=[read(ROOT/'engineering/signal_real16_v1'/f'rank{r:02d}.json') for r in range(16)]
        assert len({r['physical_device'] for r in rows})==16 and any(r['policy_parameter_gradient_norm']>0 for r in rows)
        save(ROOT/'acceptance/SIGNAL_REAL16_V1.json',dict(status='PASS_B22_REAL16_POLICY_REFERENCE_GRADIENTS_SEPARATE',time=stamp(),rows=rows,
            actual_devices=16,optimizer_updates=0,not_a_replacement_for_DDP_update_gate=True,engineering_only=True))
    finally:
        for child,_ in children:
            if child.poll() is None:child.terminate()
        for child,log in children:
            try:child.wait(timeout=60)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            log.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool']);p.add_argument('--rank',type=int,default=0)
    a=p.parse_args();worker(a.rank) if a.action=='worker' else pool()
