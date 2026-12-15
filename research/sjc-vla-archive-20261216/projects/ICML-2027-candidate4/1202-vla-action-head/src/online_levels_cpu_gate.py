"""Independent CPU DDP arithmetic and checkpoint recovery gates for online levels."""
import argparse
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.multiprocessing import start_processes
from torch.nn.parallel import DistributedDataParallel

from features_data import TASK
from lora_vlm_data import json_write, ref
from online_levels_train import (ARMS, CONTRACT_SHA, METRICS, RECOVERY_EVERY, ddp_weight, load_recovery,
                                 local_batch, losses, multiplier, recipe, save_checkpoint)


class SmallPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.out=nn.Linear(3,24)

    def forward(self, x):
        return self.out(x).view(-1,8,3)

    def package(self, provenance):
        return {"head":self.state_dict(),"provenance":provenance}

    def restore(self, package):
        self.load_state_dict(package["head"],strict=True)


def fixtures():
    gen=torch.Generator().manual_seed(32021)
    x=torch.randn(32,3,generator=gen)*.3
    bank=torch.randn(256,8,3,generator=gen)*.35
    ids=torch.stack([torch.randperm(256,generator=gen)[:128] for _ in x])
    q=torch.randint(0,13,ids.shape,generator=gen).float()/12.
    target=torch.randn(32,8,3,generator=gen)*.3
    slot=q.argmax(dim=1)
    return x,bank,ids,q,target,slot


def flat_gradient(model):
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()])


def worker(rank,init,result):
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=f"file://{init}",rank=rank,world_size=16)
    report={}
    try:
        torch.manual_seed(206)
        reference=SmallPolicy()
        unit=SmallPolicy()
        unit.load_state_dict(reference.state_dict())
        x,bank,ids,q,gt,slot=fixtures()
        wrapped=DistributedDataParallel(unit)
        for arm in ("joint-rank","joint-single"):
            labels=recipe(arm)["objective"]
            per_mode={}
            for count in (32,21):
                wrapped.zero_grad(set_to_none=True)
                reference.zero_grad(set_to_none=True)
                batch=np.arange(count)
                chosen,valid=local_batch(batch,rank)
                scale=ddp_weight(16,valid,count)
                if valid==0:
                    dummy,_=losses(reference(x[chosen]),(ids[chosen],q[chosen],gt[chosen],slot[chosen],bank),labels)
                    padding=torch.autograd.grad(dummy*scale,tuple(reference.parameters()))
                    if any(torch.count_nonzero(z) for z in padding):
                        raise AssertionError("The legal dummy should have exactly zero local gradient")
                ours,_=losses(wrapped(x[chosen]),(ids[chosen],q[chosen],gt[chosen],slot[chosen],bank),labels)
                (ours*scale).backward()
                exact,_=losses(reference(x[:count]),(ids[:count],q[:count],gt[:count],slot[:count],bank),labels)
                exact.backward()
                got,target=flat_gradient(unit),flat_gradient(reference)
                difference=(got-target).abs().max()
                if not torch.allclose(got,target,rtol=4e-5,atol=2e-7):
                    raise AssertionError(f"Actual CPU DDP does not match direct global {count} gradient")
                dist.all_reduce(difference,op=dist.ReduceOp.MAX)
                local=torch.tensor([valid,int(valid==0)],dtype=torch.int64)
                dist.all_reduce(local,op=dist.ReduceOp.SUM)
                if local.tolist()!=[count,0 if count==32 else 5]:
                    raise AssertionError("Changed real exposure or number of legal padding images")
                per_mode[str(count)]=dict(real_images=int(local[0]),dummy_photo_forwards=int(local[1]),
                                           max_gradient_abs_error=float(difference),
                                           exact_normalization_formula="local_mean * world * local_valid / global_valid",
                                           logical_rank_true_rows=[local_batch(batch,j)[1] for j in range(16)])
            report[arm]=per_mode
        if rank==0:
            json_write(result,report)
    finally:
        dist.destroy_process_group()


def one_update(model, optimizer, x):
    optimizer.zero_grad(set_to_none=True)
    (model(x).square().mean()).backward()
    optimizer.step()


def recovery_fixture(root):
    torch.manual_seed(270425)
    model=SmallPolicy()
    opt=torch.optim.AdamW(model.parameters(),lr=.00005,weight_decay=.015)
    x=torch.randn((2,3))
    one_update(model,opt,x)
    directory=root/"recovery"
    directory.mkdir()
    state=torch.get_rng_state().clone()
    profile=dict(gpus=1,updates_per_epoch=RECOVERY_EVERY+1,public_vlm={},initial_actor={},data={},
                 stage="synthetic",seed=1,arm="head-rank")
    identity={"sha256":"fixture-profile"}
    initial=dict(a={"sha256":"fixture-A","nonzero":1},b={"sha256":"fixture-B","nonzero":0})
    receipt=dict(profile_sha256=identity["sha256"],exposure_sha256="fixture-ordered",initial_adapters=initial,
                 ddp_world=1,replica_parameters_equal=True,updates=RECOVERY_EVERY,
                 training_images=RECOVERY_EVERY*2,cumulative_metrics=[2.]*len(METRICS),seconds=3.,peak_reserved_gib=4.)
    save_checkpoint(directory/f"step-{RECOVERY_EVERY:06d}", model,opt,
                    [{"cpu":state,"device":torch.zeros(8,dtype=torch.uint8)}],profile,receipt)
    after=torch.randn((2,3))
    one_update(model,opt,after)
    clone=SmallPolicy()
    recovered=torch.optim.AdamW(clone.parameters(),lr=.00005,weight_decay=.015)
    with patch("torch.cuda.set_rng_state") as device_rng:
        step,stats,elapsed,peak=load_recovery(root,identity,"fixture-ordered",initial,profile,
                                             clone,recovered,0,torch.device("cpu"))
        assert device_rng.call_count==1
    assert step==RECOVERY_EVERY and np.array_equal(stats,np.full(len(METRICS),2.)) and (elapsed,peak)==(3.,4.)
    assert torch.equal(after,torch.randn((2,3)))
    one_update(clone,recovered,after)
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),clone.parameters(),strict=True))
    # A changed checkpoint file must be refused before model restoration.
    path=directory/f"step-{RECOVERY_EVERY:06d}"/"optimizer.pt"
    with path.open("ab") as file:
        file.write(b"fixture-corruption")
    try:
        load_recovery(root,identity,"fixture-ordered",initial,profile,clone,recovered,0,torch.device("cpu"))
    except ValueError:
        return {"atomic_tensor_and_adam_recovery_equal_followup":True,"cpu_rng_bit_equal":True,
                "accelerator_rng_restore_called_with_synthetic_state":True,"corrupted_optimizer_rejected":True}
    raise AssertionError("Tampered optimizer passed checkpoint validation")


def run():
    torch.set_num_threads(1)
    cfg=recipe("joint-rank")
    assert multiplier(1,cfg)==.01 and multiplier(100,cfg)==1. and multiplier(2682,cfg)==.12
    assert 0.<multiplier(101,cfg)<1.
    for a,b in (("joint-rank","head-rank"),("joint-single","head-single")):
        r,s=recipe(a),recipe(b)
        assert r.pop("lora_lr")==8.e-5 and s.pop("lora_lr")==0. and r==s
    root=TASK/"runtime/lora_vlm_online_levels_gate"
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root,prefix=".cpu-ddp-gate-") as temp:
        t=Path(temp)
        result=t/"ddp.json"
        start_processes(worker,args=(t/"gloo-rendezvous",result),nprocs=16,join=True,start_method="fork")
        import json
        ddp=json.loads(result.read_text())
        recovery=recovery_fixture(t)
    file=TASK/"records/online-levels-cpu-gate.json"
    record=dict(status="PASS_REAL_CPU_GLOO_16_RANKS",contract_sha256=CONTRACT_SHA,
                trainer=ref(TASK/"src/online_levels_train.py"),driver=ref(Path(__file__).resolve()),
                recipes=ARMS,ddp=ddp,recovery=recovery,mode_pair_recipe_only_lr_changed=True,
                per_update_schedule={"step_1":multiplier(1,cfg),"step_100":multiplier(100,cfg),
                                     "step_2682":multiplier(2682,cfg)})
    json_write(file,record)
    print(file,flush=True)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
