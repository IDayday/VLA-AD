"""Train the official Super VLM and diffusion losses with ZeRO-3 on NAVSIM."""
import argparse
from collections import defaultdict
from datetime import timedelta
import faulthandler
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from huggingface_hub import save_torch_state_dict
import torch
from torch import distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from transformers import get_scheduler, set_seed

from full_navtest import SEED, read, utc
from prepare import TASK, write_json
from sft_data import GOALS, RELEASE, SFT, TrainDataset, collator, digest

RECIPE = SFT / 'source/alpamayo-recipes/recipes/alpamayo2_sft'
ACCUMULATION = {'vlm': 16, 'expert': 32}
LR = {'vlm': 5e-5, 'expert': 4e-4}


def release_model(stage, **placement):
    from alpamayo2_super.config import Alpamayo2SuperConfig
    from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
    from alpamayo2_sft.models.trainable_alpamayo2_super import TrainableAlpamayo2Super

    config = Alpamayo2SuperConfig.from_pretrained(RELEASE, vlm_name_or_path=RELEASE, local_files_only=True)
    if config.cotrain_expert_vlm:
        raise ValueError('Super expert stage must use a frozen VLM')
    # The recipe's wrapper expects a model; the release loader also returns loading diagnostics.
    model, loaded = Alpamayo2Super.from_pretrained.__func__(
        TrainableAlpamayo2Super, RELEASE, config=config, training_stage=stage, dtype=torch.bfloat16,
        attn_implementation='sdpa', local_files_only=True, output_loading_info=True, **placement,
    )
    for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
        if loaded.get(key):
            raise ValueError(f'Super release {key}: {loaded[key]}')
    model.set_training_stage(stage)
    return model


def load_overlay(model, directory, prefix, *, zero3=False):
    from safetensors import safe_open

    if zero3:
        import deepspeed

    candidates = {name: parameter for name, parameter in model.named_parameters() if name.startswith(prefix)}
    shards = sorted(directory.glob('*.safetensors'))
    if not shards:
        raise FileNotFoundError(directory)
    remaining = set(candidates)
    for shard in shards:
        with safe_open(shard, framework='pt', device='cpu') as source:
            for name in sorted(source.keys()):
                if name not in remaining:
                    raise ValueError(f'Unexpected or duplicate tensor {name} in {directory}')
                parameter = candidates[name]
                with torch.no_grad():
                    if zero3:
                        with deepspeed.zero.GatheredParameters([parameter], modifier_rank=0):
                            if dist.get_rank() == 0:
                                parameter.copy_(source.get_tensor(name))
                    else:
                        parameter.copy_(source.get_tensor(name))
                remaining.remove(name)
    if remaining:
        raise ValueError(f'{len(remaining)} tensors missing in {directory}: {sorted(remaining)[:5]}')


def ds_config(stage, world, accum, offload, serial_comm=False):
    variant = 'zero3_optimizer_offload.json' if offload else 'zero3.json'
    config = read(RECIPE / 'configs/deepspeed' / variant)
    config.update(bf16={'enabled': True}, train_micro_batch_size_per_gpu=1,
                  gradient_accumulation_steps=accum, train_batch_size=world * accum, gradient_clipping=1.0,
                  zero_allow_untested_optimizer=True, steps_per_print=10**9)
    if offload:
        config['zero_force_ds_cpu_optimizer'] = False
    if serial_comm:
        zero = config['zero_optimization']
        zero['overlap_comm'] = False
        zero['stage3_prefetch_bucket_size'] = 0
    return config


def build_optimizer(model, stage, offload):
    from alpamayo2_sft.trainer import Alpamayo2SuperTrainer

    decay = set(Alpamayo2SuperTrainer.get_decay_parameter_names(None, model))
    params = defaultdict(list)
    expected = f'{stage}.'
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if not name.startswith(expected):
                raise ValueError(f'{stage} unexpectedly updates {name}')
            lr = LR[stage] * (0.1 if stage == 'vlm' and name.startswith('vlm.model.visual.') else 1.)
            params[lr, 0.1 if name in decay else 0.0].append(parameter)
    groups = [{'params': group, 'lr': lr, 'weight_decay': wd} for (lr, wd), group in params.items()]
    if not groups:
        raise ValueError(f'No trainable {stage} parameters')
    return torch.optim.AdamW(groups, lr=LR[stage], betas=(.9, .95), eps=1e-8, fused=not offload)


def fingerprint(model, full_frozen):
    """Hash each rank's ZeRO partition and a stable subset of trainable values."""
    frozen, trainable = hashlib.sha256(), hashlib.sha256()
    counts = {'trainable': 0, 'frozen': 0}
    for name, parameter in model.named_parameters():
        tensor = getattr(parameter, 'ds_tensor', parameter).detach().reshape(-1)
        group, hasher = ('trainable', trainable) if parameter.requires_grad else ('frozen', frozen)
        counts[group] += int(getattr(parameter, 'ds_numel', parameter.numel()))
        hasher.update(name.encode())
        if parameter.requires_grad or not full_frozen:
            tensor = tensor[::max(1, tensor.numel() // 64)][:64].contiguous()
        hasher.update(tensor.cpu().view(torch.uint8).numpy().tobytes())
    return dict(counts, frozen_sha256=frozen.hexdigest(), sampled_trainable_sha256=trainable.hexdigest())


def export_model(engine, output):
    state = engine._zero3_consolidated_16bit_state_dict(exclude_frozen_parameters=True)
    if dist.get_rank() == 0:
        active = {name for name, parameter in engine.module.named_parameters() if parameter.requires_grad}
        if not active.issubset(state):
            raise ValueError('Consolidated checkpoint is missing trainable weights')
        output.mkdir(parents=True, exist_ok=True)
        save_torch_state_dict({name: state[name] for name in sorted(active)}, output, max_shard_size='4GB')
    dist.barrier()


def save_checkpoint(engine, output, step, micros, seen, gate, stage, smoke):
    directory = output / f'checkpoint-{gate:02d}'
    client = {'step': step, 'micros': micros, 'unique_scenes': seen, 'stage': stage, 'seed': SEED}
    engine.save_checkpoint(str(directory), tag='zero', client_state=client, exclude_frozen_parameters=True)
    if not smoke:
        export_model(engine, directory / 'weights')
    rank = dist.get_rank()
    write_json(directory / f'rng-{rank:02d}.json', {'cpu': torch.get_rng_state().tolist(),
               'device': torch.cuda.get_rng_state().tolist()})
    dist.barrier()
    if rank == 0:
        write_json(directory / 'accepted.json', client | {'status': 'PASS', 'time': utc()})
    return directory


def restore(engine, directory, stage, world):
    if directory is None:
        return 0, 0
    prior = read(directory / 'accepted.json')
    location, state = engine.load_checkpoint(str(directory), tag='zero', load_module_strict=False)
    if location is None or any(state[key] != prior[key] for key in ('step', 'micros', 'stage', 'seed')):
        raise ValueError(f'Checkpoint identity differs: {directory}')
    if prior['stage'] != stage or engine.global_steps != prior['step']:
        raise ValueError(f'Optimizer progress differs: {directory}')
    for rank in range(world):
        if not (directory / f'rng-{rank:02d}.json').exists():
            raise ValueError('Checkpoint is missing rank RNG state')
    states = read(directory / f'rng-{dist.get_rank():02d}.json')
    torch.set_rng_state(torch.tensor(states['cpu'], dtype=torch.uint8))
    torch.cuda.set_rng_state(torch.tensor(states['device'], dtype=torch.uint8))
    return prior['step'], prior['micros']


def publish(done, total, phase):
    if int(os.environ.get('RANK', '0')) != 0:
        return
    sys.path.insert(0, str(TASK.parents[1] / 'compute-pool'))
    from poollib.monitor import progress

    if os.environ.get('COMPUTE_POOL_RUN_DIR'):
        progress(done, total, phase)


def train(args):
    import deepspeed
    from deepspeed.utils import nvtx
    from transformers.integrations import HfDeepSpeedConfig

    # The PPU image's NVTX binding lacks DeepSpeed 0.19's Domain range methods.
    nvtx.enable_nvtx = False
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ['LOCAL_RANK'])
    if not args.smoke and world != 16:
        raise ValueError('The formal epoch requires one 16-PPU node')
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    deepspeed.init_distributed('nccl', timeout=timedelta(minutes=8))
    set_seed(SEED)
    accum = 1 if args.smoke else ACCUMULATION[args.stage]
    frozen = read(SFT / 'input-accepted.json')
    manifest = SFT / 'train.json'
    if frozen['hashes']['train'] != digest(manifest):
        raise ValueError('Unexpected frozen TRAIN manifest')
    rows = read(manifest)
    navigation = None
    if args.smoke:
        rows = rows[:2 * world]
    else:
        nav = read(SFT / 'train-navigation.json')
        if nav['status'] != 'PASS' or nav['train_sha256'] != frozen['hashes']['train'] or set(nav['commands']) != {r['token'] for r in rows}:
            raise ValueError('TRAIN navigation cache differs from the frozen manifest')
        navigation = nav['commands']
    per_rank = math.ceil(len(rows) / world)
    total_updates = math.ceil(per_rank / accum)
    warmup = 0 if args.smoke else max(1, round(total_updates * 0.04))
    config = ds_config(args.stage, world, accum, args.offload, args.serial_comm)
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        write_json(args.output / 'run.json', {'status': 'RUNNING', 'stage': args.stage, 'seed': SEED,
                   'samples': len(rows), 'world': world, 'ds_config': config, 'smoke': args.smoke,
                   'lr': LR[args.stage], 'updates': total_updates, 'warmup': warmup,
                   'sampler_padding': per_rank * world - len(rows), 'time': utc(),
                   'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(device),
                   'deepspeed': deepspeed.__version__, 'nvtx': nvtx.enable_nvtx,
                   'vlm_overlay': str(args.vlm) if args.vlm else None})
    publish(0, 3, 'initialize')
    hf_config = HfDeepSpeedConfig(config)
    model = release_model(args.stage)
    publish(1, 3, 'initialize')
    if args.vlm is not None:
        load_overlay(model, args.vlm, 'vlm.', zero3=True)
    model.train()
    if args.stage == 'vlm':
        model.gradient_checkpointing_enable({'use_reentrant': False})
        model.expert.eval()
    else:
        model.vlm.eval()
    optimizer = build_optimizer(model, args.stage, args.offload)
    scheduler = get_scheduler('cosine_with_min_lr', optimizer, num_warmup_steps=warmup,
                              num_training_steps=total_updates, scheduler_specific_kwargs={'min_lr_rate': .01})
    engine, optimizer, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, lr_scheduler=scheduler, config=config)
    publish(2, 3, 'initialize')
    step, done_micros = restore(engine, args.resume, args.stage, world)
    before = fingerprint(model, args.smoke)
    evidence_dir = args.output
    if args.resume is not None:
        evidence_dir = args.output / f'resume-from-{step:05d}'
        evidence_dir.mkdir(exist_ok=True)
        if args.smoke:
            previous = read(args.output / f'rank-{rank:02d}-after.json')
            if any(before[key] != previous[key] for key in before):
                raise ValueError(f'Rank {rank} did not reproduce the saved parameter fingerprints')
    write_json(evidence_dir / f'rank-{rank:02d}-before.json', before)
    batcher = TrainDataset(rows, model.config, navigation)
    sampler = list(DistributedSampler(batcher, num_replicas=world, rank=rank, seed=SEED, drop_last=False))
    if len(sampler) != per_rank:
        raise ValueError('Distributed sampler length differs from the epoch schedule')
    # Seed the data loader separately so restarting a loader does not consume model RNG.
    loader = DataLoader(batcher, batch_size=1, sampler=sampler[done_micros:], num_workers=args.workers,
                        pin_memory=True, collate_fn=collator(model.config), generator=torch.Generator().manual_seed(SEED + rank))
    phase = 'engineering' if args.smoke else 'train'
    publish(min(done_micros * world, len(rows)), len(rows), phase)
    if args.smoke:
        faulthandler.dump_traceback_later(150, repeat=True)
    gates = (world, len(rows)) if args.smoke else GOALS
    gate_number = sum(min(done_micros * world, len(rows)) >= goal for goal in gates)
    group_loss = None
    since_update = time.monotonic()
    for micro, batch in enumerate(loader, start=done_micros + 1):
        from alpamayo2_super.helper import to_device

        token = batch.pop('case_tokens')[0]
        if token != rows[sampler[micro - 1]]['token']:
            raise ValueError('Distributed sampler identity changed')
        pack = to_device(batch, device)
        boundary = micro % accum == 0 or micro == per_rank
        engine.set_gradient_accumulation_boundary(boundary)
        group_length = min(accum, per_rank - (micro - 1) // accum * accum)
        if args.smoke and rank == 0:
            print(f'Smoke update {step + 1} forward', flush=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = engine(**pack).loss
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite loss for {token} on rank {rank}')
        part = loss.detach().float() / group_length
        group_loss = part if group_loss is None else group_loss + part
        if args.smoke and rank == 0:
            print(f'Smoke update {step + 1} backward', flush=True)
        engine.backward(loss * (accum / group_length))
        if args.smoke and rank == 0:
            print(f'Smoke update {step + 1} optimizer', flush=True)
        engine.step()
        if not boundary:
            continue
        step += 1
        if engine.global_steps != step:
            raise ValueError('ZeRO optimizer did not reach the scheduled update')
        grad_norm = float(engine.get_global_grad_norm())
        if not (0 < grad_norm < math.inf):
            raise ValueError(f'Invalid global gradient at update {step}: {grad_norm}')
        dist.all_reduce(group_loss, op=dist.ReduceOp.SUM)
        group_loss /= world
        seen = min(micro * world, len(rows))
        if rank == 0:
            record = {'update': step, 'unique_scenes': seen, 'sampler_padding_consumed': micro * world - seen,
                      'loss': group_loss.item(), 'grad_norm': grad_norm, 'lr': optimizer.param_groups[0]['lr'],
                      'seconds': time.monotonic() - since_update, 'time': utc(),
                      'peak_cuda_gib': torch.cuda.max_memory_allocated() / 2**30}
            with (args.output / 'updates.jsonl').open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
            print(record, flush=True)
        group_loss = None
        publish(seen, len(rows), phase)
        if gate_number < len(gates) and seen >= gates[gate_number]:
            gate_number += 1
            if not args.smoke or step == 1:
                save_checkpoint(engine, args.output, step, micro, seen, gate_number, args.stage, args.smoke)
        since_update = time.monotonic()
        if args.stop_after and step >= args.stop_after:
            break
    if args.smoke:
        faulthandler.cancel_dump_traceback_later()
    after = fingerprint(model, args.smoke)
    if before['frozen_sha256'] != after['frozen_sha256'] or before['sampled_trainable_sha256'] == after['sampled_trainable_sha256']:
        raise ValueError('Frozen or trainable parameter fingerprint failed')
    write_json(evidence_dir / f'rank-{rank:02d}-after.json', after | {'step': step})
    peak = torch.tensor(torch.cuda.max_memory_allocated(), device=device)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    dist.barrier()
    if rank == 0:
        write_json(args.output / ('resumed-accepted.json' if args.smoke and args.resume else 'accepted.json'),
                   {'status': 'PASS', 'stage': args.stage, 'time': utc(), 'world': world, 'seed': SEED,
                    'steps': step, 'train_scenes': seen, 'gates': gate_number, 'peak_cuda_gib': peak.item() / 2**30,
                    'smoke': args.smoke, 'resumed': str(args.resume) if args.resume else None})
    dist.destroy_process_group()
    del hf_config


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('vlm', 'expert'))
    p.add_argument('output', type=Path)
    p.add_argument('--vlm', type=Path)
    p.add_argument('--resume', type=Path)
    p.add_argument('--stop-after', type=int)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--offload', action='store_true')
    p.add_argument('--serial-comm', action='store_true')
    p.add_argument('--smoke', action='store_true')
    train(p.parse_args())
