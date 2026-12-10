#!/usr/bin/env python3
"""Joint recovery G/S updates, with native V2 labels for current candidates."""
import argparse
import hashlib
import itertools
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from navsim.agents.qwen_drive_64.losses import GeneratorLossConfig, generator_loss
from online_recovery_oracle import OnlineRecoveryOracleClient
from tools.qwen_drive_64.inference import FrozenPlanner
from tools.qwen_drive_64.training_data import INPUT_KEYS

p = argparse.ArgumentParser()
p.add_argument('--manifest', type=Path, required=True)
p.add_argument('--online-scenes', type=Path, required=True)
p.add_argument('--checkpoint', type=Path, required=True)
p.add_argument('--oracle-root', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--epochs', type=int, default=1)
p.add_argument('--recovery-per-rank', type=int, default=4)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--workers', type=int, default=2)
p.add_argument('--save-every', type=int, default=100)
p.add_argument('--distill-weight', type=float, default=1.)
p.add_argument('--generator-distill-weight', type=float, default=0.)
p.add_argument('--max-steps', type=int, default=0)
p.add_argument('--resume', type=Path)
a = p.parse_args()
assert a.epochs > 0 and a.recovery_per_rank > 0 and a.workers >= 0 and a.distill_weight >= 0 and a.generator_distill_weight >= 0
dist.init_process_group(backend='nccl')
rank, world = dist.get_rank(), dist.get_world_size()
local = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local)
device = torch.device('cuda', local)
torch.set_num_threads(2)
m = json.loads(a.manifest.read_text())
recovery, dev, replay = m['recovery_train'], m['recovery_dev'], m['replay_train']
online = json.loads(a.online_scenes.read_text())['scenes']
assert recovery and replay and online and not m.get('navhard_used_in_training', False)
assert not ({x['source_log'] for x in recovery} & {x['source_log'] for x in dev})
train_ids = {x['token'] for x in recovery}
assert all(x['token'] in train_ids for x in online)
if not a.max_steps and (len(recovery) < 50000 or len(online) < 1000):
    raise RuntimeError('joint training requires at least 50k recovery and 1k actual labeled-context scenes')

torch.manual_seed(a.seed + rank)
np.random.seed(a.seed + rank)
planner = FrozenPlanner(a.checkpoint, device)
model = planner.model
model.set_scorer_training()
model.v2_comfort_head.requires_grad_(False)
model.v2_temporal_head.requires_grad_(False)
scorer_names = {n for n, p in model.named_parameters() if p.requires_grad}
model.requires_grad_(False)
dense = model.base.base
dense.set_generator_training()
generator_names = {n for n, p in model.named_parameters() if p.requires_grad}
for n, parameter in model.named_parameters():
    parameter.requires_grad_(n in scorer_names or n in generator_names)
assert generator_names and scorer_names
model.train()
teacher = FrozenPlanner(a.checkpoint, device).model.eval().requires_grad_(False)
cfg = GeneratorLossConfig(matching='nearest_wta', anchor_weight=.001, anchor_warmup_steps=2000,
                          selective_proposal_quality_weight=0.)


class JointNet(torch.nn.Module):
    def __init__(self, student, reference):
        super().__init__()
        self.student, self.reference = student, reference

    def forward(self, batch, target, score_batch, replay_batch, step):
        batch.update(targets=target[:, None], target_mask=torch.ones((len(target), 1), device=device, dtype=torch.bool),
                     imitation_target_mask=torch.ones((len(target), 1), device=device, dtype=torch.bool))
        generated = self.student.base.base.generate(batch)
        g = generator_loss(generated, batch, self.student.base.base.heads.anchors, step, cfg)
        g_distill = generated['trajectories'].float().sum() * 0.
        if a.generator_distill_weight:
            with torch.no_grad():
                teacher_trajectories = self.reference.generate(batch)['trajectories'].float()
            student_trajectories = generated['trajectories'].float()
            angle = student_trajectories[..., 2] - teacher_trajectories[..., 2]
            angle = torch.atan2(torch.sin(angle), torch.cos(angle))
            g_distill = (F.smooth_l1_loss(student_trajectories[..., :2] / 10., teacher_trajectories[..., :2] / 10.)
                         + .2 * F.smooth_l1_loss(angle, torch.zeros_like(angle)))
        # This path generates the 64 candidates from the *current* student;
        # no cached-candidate substitution is accepted.
        scored = self.student(score_batch, selection='scorer')
        with torch.no_grad():
            real_traj = self.reference.generate(replay_batch)['trajectories']
            reference = self.reference.score_trajectories(replay_batch, real_traj)
        student_real = self.student.score_trajectories(replay_batch, real_traj)
        distill = (F.mse_loss(student_real['scores'].float(), reference['scores'].float())
                   + F.mse_loss(student_real['v2_component_logits'].float().sigmoid(), reference['v2_component_logits'].float().sigmoid())
                   + F.mse_loss(student_real['v2_comfort_logits'].float().sigmoid(), reference['v2_comfort_logits'].float().sigmoid()))
        return (g['loss'] + a.generator_distill_weight * g_distill, g['match'].detach(), scored['trajectories'], scored['v2_single_logits'],
                scored['v2_component_logits'], distill, g_distill.detach())


net = DDP(JointNet(model, teacher), device_ids=[local], find_unused_parameters=True, broadcast_buffers=False)
params = [x for x in model.parameters() if x.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=.01, betas=(.9, .95), fused=True)
client = OnlineRecoveryOracleClient(a.oracle_root)


class Pairs(Dataset):
    epoch = 0

    def __len__(self):
        return len(recovery)

    @staticmethod
    def load(row, include_target=True):
        root, token = Path(row['feature_root']), row['token']
        f = torch.load(root / 'prefix' / f'{token}.pt', map_location='cpu', weights_only=False)
        d = torch.load(root / 'dense' / f'{token}.pt', map_location='cpu', weights_only=False)
        if f['token'] != token or d['token'] != token:
            raise ValueError('feature token mismatch')
        result = {**{k: f[k] for k in INPUT_KEYS}, 'dense_prefix': d['dense_prefix']}
        if include_target:
            result['target'] = torch.tensor(row['target'], dtype=torch.float32)
        return result

    def __getitem__(self, index):
        row = recovery[index]
        key = f'{a.seed}:{self.epoch}:{row["token"]}'.encode()
        h = hashlib.blake2b(key, digest_size=16).digest()
        real = replay[int.from_bytes(h[:8], 'little') % len(replay)]
        scored = online[int.from_bytes(h[8:], 'little') % len(online)]
        return self.load(row), self.load(real), self.load(scored, False), scored['token'], scored['context_path']


data = Pairs()
sampler = DistributedSampler(data, num_replicas=world, rank=rank, shuffle=True, seed=a.seed, drop_last=False)
loader_rng = torch.Generator()
loader_args = dict(dataset=data, batch_size=a.recovery_per_rank, sampler=sampler, num_workers=a.workers,
                   pin_memory=True, generator=loader_rng)
if a.workers:
    loader_args['prefetch_factor'] = 2
class SkipCompletedSampler(torch.utils.data.Sampler):
    def __init__(self, sampler, skip):
        self.sampler, self.skip = sampler, skip
        if skip < 0 or skip >= len(sampler):
            raise ValueError('resume sampler skip out of range')
    def __iter__(self):
        return itertools.islice(iter(self.sampler), self.skip, None)
    def __len__(self):
        return len(self.sampler) - self.skip

run = {'manifest': str(a.manifest.resolve()), 'online_scenes': str(a.online_scenes.resolve()),
       'source_checkpoint': str(a.checkpoint.resolve()), 'oracle_root': str(a.oracle_root.resolve()),
       'recovery_scenes': len(recovery), 'online_context_scenes': len(online), 'replay_scenes': len(replay),
       'world_size': world, 'recovery_per_rank': a.recovery_per_rank, 'real_per_rank': a.recovery_per_rank,
       'scorer_scenes_per_rank_per_step': 1, 'epochs': a.epochs, 'seed': a.seed,
       'native_labels': 'current-64 reactive V2 single-frame, no adjacent EC target',
       'generator_parameters': len(generator_names), 'scorer_parameters': len(scorer_names),
       'replay_distill_weight': a.distill_weight, 'frozen_visual_prefix': True}
if a.generator_distill_weight:
    run.update(generator_distill_weight=a.generator_distill_weight,
               generator_distill_scope='all 64 same-observation trajectories; student train-mode dropout, teacher eval')
start_epoch = start_batch = step = 0
if a.resume:
    saved = torch.load(a.resume, map_location=device, weights_only=False)
    if saved['run'] != run:
        raise ValueError('resume recipe differs')
    model.load_state_dict(saved['model'])
    opt.load_state_dict(saved['optimizer'])
    start_epoch, start_batch, step = saved['epoch'], saved['next_batch'], saved['step']
    rng = saved['rng_by_rank'][rank]
    torch.set_rng_state(rng['cpu'].cpu())
    torch.cuda.set_rng_state(rng['cuda'].cpu(), device)
if rank == 0:
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
dist.barrier()
stop = {'value': False}
signal.signal(signal.SIGTERM, lambda *_: stop.update(value=True))
signal.signal(signal.SIGINT, lambda *_: stop.update(value=True))
log = (a.out / 'metrics.jsonl').open('a', buffering=1) if rank == 0 else None
started = time.time()


def save(epoch, next_batch, state):
    local_rng = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device)}
    rngs = [None] * world
    dist.all_gather_object(rngs, local_rng)
    if rank == 0:
        cpu_model = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        saved = {'run': run, 'model': cpu_model, 'optimizer': opt.state_dict(), 'epoch': epoch,
                 'next_batch': next_batch, 'step': step, 'rng_by_rank': rngs}
        tmp = a.out / 'resume.tmp'
        torch.save(saved, tmp)
        tmp.replace(a.out / 'resume.pt')
        checkpoint = dict(planner.checkpoint)
        checkpoint['model'] = cpu_model
        checkpoint['recipe'] = dict(checkpoint['recipe'], online_recovery_joint=run)
        checkpoint['step'] = int(planner.checkpoint['step']) + step
        checkpoint['formal_training'] = False
        checkpoint['recovery_joint_updates'] = step
        tmp = a.out / 'checkpoint.tmp'
        torch.save(checkpoint, tmp)
        tmp.replace(a.out / 'checkpoint.pt')
        (a.out / 'status.json').write_text(json.dumps({'state': state, 'updates': step, 'epoch': epoch, 'next_batch': next_batch}) + '\n')
    dist.barrier()


done = False
for epoch in range(start_epoch, a.epochs):
    sampler.set_epoch(epoch)
    data.epoch = epoch
    loader_rng.manual_seed(a.seed + epoch * world + rank)
    batch_offset = start_batch if epoch == start_epoch else 0
    loader_args['sampler'] = SkipCompletedSampler(sampler, batch_offset * a.recovery_per_rank)
    loader = DataLoader(**loader_args)
    if rank == 0 and batch_offset:
        print(f'resume: skipped {batch_offset} completed batches before dataset loading', flush=True)
    if a.max_steps and step >= a.max_steps:
        break
    for batch_index, (syn, real, scored, tokens, contexts) in enumerate(loader, start=batch_offset):
        keys = INPUT_KEYS + ('dense_prefix',)
        batch = {k: torch.cat((syn[k], real[k]), 0).to(device, non_blocking=True) for k in keys}
        target = torch.cat((syn['target'], real['target']), 0).to(device, non_blocking=True)
        score_batch = {k: scored[k][:1].to(device, non_blocking=True) for k in keys}
        replay_batch = {k: real[k][:1].to(device, non_blocking=True) for k in keys}
        opt.zero_grad(set_to_none=True)
        with sdpa_kernel(SDPBackend.MATH):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                g, match, trajectories, logits, components, distill, g_distill = net(batch, target, score_batch, replay_batch, step)
            labels = client.score(tokens[0], contexts[0], trajectories[0].detach().float().cpu().numpy())
            truth = torch.as_tensor(labels['v2_single_frame_total'], device=device).float()[None]
            component_truth = torch.as_tensor(labels['v2_component_values'], device=device).float()[None]
            if not labels['v2_component_mask'].all() or truth.shape != (1, 64) or component_truth.shape != (1, 64, 8):
                raise ValueError('current candidate native supervision incomplete')
            single = logits.float().sigmoid()
            value = F.smooth_l1_loss(single, truth)
            component = F.binary_cross_entropy_with_logits(components.float(), component_truth)
            regret = (truth.max(-1).values - (F.softmax(single / .05, -1) * truth).sum(-1)).mean()
            loss = g + value + .5 * component + .3 * regret + a.distill_weight * distill
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite online joint loss')
            loss.backward()
        g_norm = torch.nn.utils.clip_grad_norm_([p for n, p in model.named_parameters() if n in generator_names], 1., error_if_nonfinite=True)
        s_norm = torch.nn.utils.clip_grad_norm_([p for n, p in model.named_parameters() if n in scorer_names and n not in generator_names], 1., error_if_nonfinite=True)
        opt.step()
        step += 1
        if rank == 0 and (step == 1 or step % 10 == 0):
            log.write(json.dumps({'step': step, 'epoch': epoch, 'batch': batch_index, 'loss': float(loss.detach()),
                                  'generator_loss': float(g.detach()), 'match': float(match), 'scorer_value_loss': float(value.detach()),
                                  'component_loss': float(component.detach()), 'regret': float(regret.detach()),
                                  'replay_distill': float(distill.detach()), 'generator_distill': float(g_distill), 'generator_grad_norm': float(g_norm),
                                  'scorer_grad_norm': float(s_norm), 'oracle_candidates_per_rank': 64,
                                  'seconds': time.time() - started}) + '\n')
        flag = torch.tensor([int(stop['value'])], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        last = batch_index + 1 == batch_offset + len(loader)
        next_epoch, next_batch = (epoch + 1, 0) if last else (epoch, batch_index + 1)
        limit = bool(a.max_steps and step >= a.max_steps)
        if step % a.save_every == 0 or flag.item() or limit or (last and epoch + 1 == a.epochs):
            state = 'stopped' if flag.item() else ('smoke_complete' if limit else ('complete' if last and epoch + 1 == a.epochs else 'running'))
            save(next_epoch, next_batch, state)
        if flag.item() or limit:
            done = True
            break
    if done:
        break
dist.destroy_process_group()
