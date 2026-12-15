"""Native joint SFT with Q/V adapters and a separately trained action expert."""
from contextlib import nullcontext
from datetime import timedelta
import argparse
import math
import os
from pathlib import Path
import shutil
import time

from accelerate.utils import send_to_device
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from safetensors.torch import save_file
from transformers import get_cosine_with_min_lr_schedule_with_warmup, set_seed

from alpamayo2edge_sft.models.trainable_alpamayo2_edge import TrainableAlpamayo2Edge
from common import BASE, E4_TASK, EPOCHS, REC, STEPS, WORK, digest, progress, read, write
from navsim_data import NavsimDataset, load, observation


class Adapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        kwargs = dict(device=base.weight.device, dtype=base.weight.dtype, bias=False)
        self.a = nn.Linear(base.in_features, 32, **kwargs)
        self.b = nn.Linear(32, base.out_features, **kwargs)
        nn.init.zeros_(self.b.weight)

    def forward(self, inputs):
        return self.base(inputs) + self.b(self.a(inputs))


class Mixed(NavsimDataset):
    def __init__(self, entries, model_config, cfg):
        self.entries = entries
        self.rows = [r["row"] for r in entries]
        self.directory = WORK / "index"
        self.wide = cfg.wide
        self.bounds = {int(k): tuple(v) for k,v in cfg.camera_pixel_bounds.items()}
        self.preprocess = instantiate(cfg.preprocess, _partial_=True)(model_config=model_config)


def add_adapters(model):
    model.requires_grad_(False)
    model.expert.requires_grad_(True)
    layers = model.vlm.model.language_model.layers
    assert len(layers) == 28
    adapters = {}
    for i, layer in enumerate(layers):
        for kind in ("q_proj", "v_proj"):
            module = Adapter(getattr(layer.self_attn, kind))
            setattr(layer.self_attn, kind, module)
            adapters[f"vlm.model.language_model.layers.{i}.self_attn.{kind}"] = module
    return adapters


def training(model):
    model.train()
    model.vlm.model.visual.eval()
    model.vlm.model.projector.eval()


def initial_parity(model, adapters, pack, device):
    data = send_to_device(pack, device)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        torch.manual_seed(42)
        before = model(**data).loss.item()
        for name, module in adapters.items():
            path, proj = name.rsplit(".", 1)
            setattr(model.get_submodule(path), proj, module.base)
        torch.manual_seed(42)
        after = model(**data).loss.item()
        for name, module in adapters.items():
            path, proj = name.rsplit(".", 1)
            setattr(model.get_submodule(path), proj, module)
    assert math.isfinite(before) and abs(before - after) < 1e-6
    return before


def gradient_audit(model, adapter, pack, device):
    probe = adapter.b.weight
    expert = model.expert.action_out_proj.weight
    losses = []
    original = model._run_expert_training

    def capture(*a, **kw):
        out = original(*a, **kw)
        losses.append(out.loss)
        return out

    model._run_expert_training = capture
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**send_to_device(pack, device))
    finally:
        model._run_expert_training = original
    expert_to_adapter, expert_grad = torch.autograd.grad(losses[0], (probe, expert), retain_graph=True, allow_unused=True)
    assert expert_to_adapter is None and expert_grad is not None and torch.count_nonzero(expert_grad)
    ce_grad, = torch.autograd.grad(out.loss, (probe,))
    assert torch.isfinite(ce_grad).all() and torch.count_nonzero(ce_grad)
    return dict(ce_lora_norm=ce_grad.float().norm().item(), expert_norm=expert_grad.float().norm().item())


def checkpoint(model, adapters, optimizer, scheduler, folder, rank, devices, step, epoch, binding):
    pending = folder.with_name(folder.name + ".writing")
    if rank == 0:
        pending.mkdir(parents=True, exist_ok=True)
    if devices > 1:
        torch.distributed.barrier()
    torch.save(dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), pending / f"rng-{rank}.pt")
    if rank == 0:
        tuned = {n: p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}
        torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), weights=tuned,
                        step=step, epoch=epoch, binding=binding), pending / "resume.pt")
        native = pending / "native"
        native.mkdir(exist_ok=True)
        state = {}
        with torch.no_grad():
            for name, tensor in model.state_dict().items():
                if any(name.endswith(s) and name.rsplit(".", 2)[0] in adapters
                       for s in (".a.weight", ".b.weight", ".base.weight", ".base.bias")):
                    continue
                state[name] = tensor.cpu().contiguous()
            max_error = 0.
            for path, module in adapters.items():
                merged = module.base.weight + module.b.weight @ module.a.weight
                test = torch.linspace(-.1, .1, module.base.in_features, device=merged.device)[None]
                expected = module(test)
                actual = nn.functional.linear(test, merged, module.base.bias)
                max_error = max(max_error, (expected - actual).abs().max().item())
                torch.testing.assert_close(expected, actual, rtol=1e-5, atol=3e-6)
                state[path + ".weight"] = merged.cpu().contiguous()
                if module.base.bias is not None:
                    state[path + ".bias"] = module.base.bias.cpu().contiguous()
            from safetensors import safe_open
            with safe_open(BASE / "model.safetensors", framework="pt") as source:
                assert state.keys() == set(source.keys()), (state.keys() - set(source.keys()), set(source.keys()) - state.keys())
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
                shutil.copyfile(BASE / name, native / name)
            save_file(state, native / "model.safetensors", metadata={"format": "pt"})
        write(pending / "accepted.json", dict(status="PASS", step=step, epoch=epoch,
            world_size=devices, max_merge_error=max_error, sha256=digest(native / "model.safetensors"),
            resume_sha256=digest(pending / "resume.pt"), manifest=binding))
        pending.rename(folder)
    if devices > 1:
        torch.distributed.barrier()


def train(args):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    devices = int(os.environ.get("WORLD_SIZE", 1))
    assert devices == (1 if args.mode == "dsw" else 16)
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if devices > 1:
        torch.distributed.init_process_group("nccl", timeout=timedelta(minutes=20))
    set_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = OmegaConf.load(E4_TASK / "configs/joint.yaml")
    model = TrainableAlpamayo2Edge.from_pretrained(str(BASE), dtype=torch.float32,
        attn_implementation="sdpa", training_stage="joint", qk_gradient_layout=False,
        require_complete_weights=True, loss_weights=OmegaConf.to_container(cfg.model.loss_weights),
        lm_token_loss_weights=OmegaConf.to_container(cfg.model.lm_token_loss_weights)).to(device)
    adapters = add_adapters(model)
    lora = [p for module in adapters.values() for inner in (module.a,module.b) for p in inner.parameters()]
    expert = list(model.expert.parameters())
    assert [sum(p.numel() for p in g) for g in (lora,expert)] == [6422528,198769666]
    assert {id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in lora + expert}
    collate = instantiate(cfg.data.collator, _partial_=True)(model_config=model.config)
    receipt = read(REC / "data.json")
    base = receipt["base"]
    if rank == 0:
        assert all(digest(BASE / name) == value for name,value in base.items())
    smoke = read(WORK / "index/smoke.json")
    if args.mode == "dsw":
        data = Mixed(smoke, model.config, cfg.data.train_dataset)
        example = data[0]
        parity = initial_parity(model, adapters, collate([example]), device)
        training(model)
        audit = gradient_audit(model, next(iter(adapters.values())), collate([example]), device)
        counts = []
        for i in range(4):
            sample = data[i]
            batch = collate([sample])
            assert sample["ego_future_xyz"].shape == (1,64,3) and sample["ego_history_xyz"].shape == (1,20,3)
            assert sample["clip_id"] == smoke[i]["row"][0]
            root, frames, inputs = load(WORK / "index" / (smoke[i]["row"][1]+".inputs.pkl"))
            ix = smoke[i]["row"][2]
            raw = observation(root,[frames[j] for j in range(ix-3,ix+1)],*inputs[ix],data.wide,data.bounds)
            assert len(raw["image_frames"]) == 22
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**send_to_device(batch,device)).loss.item()
            assert math.isfinite(loss)
            counts.append(dict(source=smoke[i]["source"], token=sample["clip_id"], loss=loss))
        write(REC / "dsw.json", dict(status="PASS", parity=parity, audit=audit, examples=counts,
                                   peak_mib=torch.cuda.max_memory_allocated()//2**20))
        print(read(REC / "dsw.json"))
        return
    training(model)
    formal = args.mode == "formal"
    out = WORK / ("train" if formal else "smoke16")
    out.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW([dict(params=lora,lr=2e-5),dict(params=expert,lr=2.8e-6)],
                            betas=(.9,.95),weight_decay=.1,fused=True)
    total = STEPS*EPOCHS if formal else 2
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        opt,math.ceil(total*.04) if formal else 0,total,min_lr_rate=.01)
    binding = dict(seed=42, base=base, epochs=receipt["epochs"], total=total, world=devices)
    step = 0
    start = 1
    if args.resume is not None:
        prior = out / f"epoch-{args.resume:02d}"
        gate = read(prior / "accepted.json")
        assert gate["status"] == "PASS" and gate["resume_sha256"] == digest(prior / "resume.pt")
        saved = torch.load(prior/"resume.pt",map_location="cpu",weights_only=True)
        assert saved["binding"] == binding
        missing, unexpected = model.load_state_dict(saved["weights"],strict=False)
        assert not unexpected and not set(missing).intersection(saved["weights"])
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        step = saved["step"]
        start = saved["epoch"]+1
        rng = torch.load(prior/f"rng-{rank}.pt",map_location="cpu",weights_only=True)
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"])
        del saved
    wrapped = DistributedDataParallel(model,device_ids=[rank],broadcast_buffers=False,find_unused_parameters=True)
    for epoch in range(start, (EPOCHS if formal else 2) + 1):
        name = f"epoch-{epoch}.json" if formal else "smoke.json"
        file = WORK/"index"/name
        assert digest(file) == receipt["epochs"][name]
        entries = read(file)
        data = Mixed(entries,model.config,cfg.data.train_dataset)
        indices = [i if i<len(entries) else 0 for i in range(rank,math.ceil(len(entries)/devices)*devices,devices)]
        loader_rng = torch.Generator().manual_seed(42 + 16 * epoch + rank)
        loader = iter(torch.utils.data.DataLoader(data, sampler=indices, batch_size=1,
                      num_workers=2, collate_fn=collate, generator=loader_rng))
        for low in range(0,len(indices),4):
            began = time.monotonic()
            count = min(4,len(indices)-low)
            valid = min(len(entries)-low*devices,4*devices)
            pos = low*devices
            means = torch.zeros(3,device=device)
            opt.zero_grad(set_to_none=True)
            lr = scheduler.get_last_lr()
            for i in range(count):
                pack = send_to_device(next(loader),device)
                weight = devices / valid if pos+i*devices+rank < len(entries) else 0.
                with wrapped.no_sync() if i+1<count else nullcontext():
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        output = wrapped(**pack)
                    (output.loss*weight).backward()
                means += torch.stack((output.loss.detach(),output.vlm_ce,output.expert_diffusion)).float()*weight/devices
            norm = torch.nn.utils.clip_grad_norm_(lora+expert,1.0,error_if_nonfinite=True)
            if step == 0:
                assert all(torch.isfinite(p.grad).all() for p in lora+expert if p.grad is not None)
                assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in lora)
                assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in expert)
            opt.step()
            scheduler.step()
            step += 1
            torch.distributed.reduce(means,0)
            if rank == 0:
                record = dict(step=step,epoch=epoch,valid=valid,loss=means.tolist(),lr=lr,
                              grad_norm=float(norm),seconds=time.monotonic()-began,
                              samples=[(r["sample_id"],r["row"][0],r["source"]) for r in entries[pos:pos+valid]])
                write(out/"steps"/f"{step:04d}.json",record)
                progress(step,total,"training")
                print({k:v for k,v in record.items() if k!="samples"})
                if formal and step == 1:
                    from queue_jobs import benchmark

                    benchmark("baseline")
        del loader
        checkpoint(model,adapters,opt,scheduler,out/f"epoch-{epoch:02d}",rank,devices,step,epoch,binding)
        if rank == 0 and formal:
            from queue_jobs import benchmark

            benchmark(f"e{epoch}")
        if args.first_epoch:
            break
    if rank == 0 and not args.first_epoch:
        assert step == total
        write(out/"accepted.json",dict(status="PASS",steps=step,world_size=devices))
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("dsw","smoke16","formal"))
    parser.add_argument("--resume",type=int)
    parser.add_argument("--first-epoch",action="store_true")
    train(parser.parse_args())
