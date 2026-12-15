"""Fit paired VLM, frozen and equal-capacity post-pooling action heads."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from action_head import ActionHead, HeadConfig, utility_labels
from pack_labels import atomic_json
from train_head import atomic_checkpoint, seeded
from vlm_adapt import Adaptation, SCHEMA, norm_from_weights
from vlm_adapt_data import Panel
from vlm_prefix import TASK, WEIGHTS, WEIGHT_SHA256


def validated_rank(cache, source, rank, world):
    root = cache / f'rank-{rank:02d}'
    receipt = json.loads((root / 'PASS.json').read_text())
    identity = receipt['identity']
    if (receipt['status'] != 'PASS' or identity['rank'] != rank or identity['world'] != world or
            identity['panel_sha256'] != source.panel_sha256 or identity['manifest_sha256'] != source.manifest_sha256 or
            identity['weight_sha256'] != WEIGHT_SHA256 or identity['indices'] != source.local_rows(world, rank).tolist() or
            identity['tokens'] != [source.tokens[i] for i in identity['indices']]):
        raise ValueError(f'Native cache provenance mismatch: {root}')
    arrays = {}
    for field, (shape, dtype) in SCHEMA.items():
        array = np.load(root / f'{field}.npy', mmap_mode='c', allow_pickle=False)
        if array.shape != (len(identity['indices']), *shape) or array.dtype != dtype:
            raise ValueError(f'Native cache shape mismatch: {root / field}')
        arrays[field] = array
    return identity['indices'], arrays


class CachedPanel:
    def __init__(self, cache, source, cache_source, rank, world, device):
        self.indices = source.local_rows(world, rank)
        if source.panel_sha256 == cache_source.panel_sha256:
            _, arrays = validated_rank(cache, source, rank, world)
        else:
            if (source.split != 'TRAIN' or cache_source.split != 'TRAIN' or
                    source.tokens != cache_source.tokens[:len(source.tokens)]):
                raise ValueError('Only a verified nested TRAIN prefix can reuse another population cache')
            lookup = {int(index): i for i, index in enumerate(self.indices)}
            pending = set(lookup)
            arrays = {field: np.empty((len(self.indices), *shape), dtype=dtype)
                      for field, (shape, dtype) in SCHEMA.items()}
            for cache_rank in range(world):
                indices, shard = validated_rank(cache, cache_source, cache_rank, world)
                selected = [(j, lookup[index]) for j, index in enumerate(indices) if index in lookup]
                if not selected:
                    continue
                source_rows, destination_rows = zip(*selected, strict=True)
                for field, array in arrays.items():
                    array[list(destination_rows)] = shard[field][list(source_rows)]
                for j in source_rows:
                    pending.remove(indices[j])
            if pending:
                raise ValueError('Nested cache is missing requested TRAIN rows')
        self.fields = {field: torch.from_numpy(array).to(device) for field, array in arrays.items()}
        self.labels, self.metrics = (torch.from_numpy(value).to(device)
                                     for value in source.supervision(self.indices))


class Policy(nn.Module):
    def __init__(self, mode, device):
        super().__init__()
        self.head = ActionHead(HeadConfig(), TASK / 'cache/cells256.npz', TASK / 'cache/tracking-native-v22', device)
        self.adapt = Adaptation(*norm_from_weights(WEIGHTS, device), mode).to(device)

    def forward(self, inputs, labels, metrics):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prefix = self.adapt(inputs)
            return self.head.losses(prefix, inputs['aux'], labels, metrics)[0]


@torch.no_grad()
def evaluate(policy, cache, batch):
    policy.eval()
    actions = []
    values = []
    for start in range(0, len(cache.indices), batch):
        stop = start + batch
        fields = {name: tensor[start:stop] for name, tensor in cache.fields.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            selected, _ = policy.head.decide(policy.adapt(fields), fields['aux'])
        actions.append(selected.cpu().numpy())
        rows = torch.arange(len(selected), device=selected.device)
        chosen = cache.metrics[start:stop].transpose(1, 2)[rows, selected].float() / 250.
        values.append(utility_labels(chosen).cpu().numpy())
    return cache.indices, np.concatenate(actions), np.concatenate(values)


def run(args, rank, world, device):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    training_source = Panel(args.train_panel)
    development_source = Panel('TUNE-dev')
    if {row['session'] for row in training_source.rows} & {row['session'] for row in development_source.rows}:
        raise ValueError('Train and development recording sessions overlap')
    train_cache_panel = args.train_cache_panel or args.train_panel
    cache_source = training_source if train_cache_panel == args.train_panel else Panel(train_cache_panel)
    train = CachedPanel(args.cache / train_cache_panel, training_source, cache_source, rank, world, device)
    tune = CachedPanel(args.cache / 'TUNE-dev', development_source, development_source, rank, world, device)
    equal_size = math.ceil(len(training_source.tokens) / world)
    steps_per_epoch = math.ceil(equal_size / args.batch)
    if len(train.indices) < equal_size - 1:
        raise ValueError('Training ranks have unequal lengths')
    started = time.monotonic()
    total_steps = steps_per_epoch * args.epochs
    warm_steps = min(350, max(1, total_steps // 18))

    def lr_ratio(step):
        if step < warm_steps:
            return (step + 1) / warm_steps
        return .08 + .92 * .5 * (1 + math.cos(math.pi * (step - warm_steps) / max(1, total_steps - warm_steps)))

    spec = []
    if rank == 0 and 'COMPUTE_POOL_RUN_DIR' in os.environ:
        import sys
        sys.path.insert(0, '/mnt/workspace/compute-pool')
        from poollib.monitor import progress
        progress(0, len(args.seeds) * len(args.modes) * args.epochs, 'vlm_adapt_training')
    else:
        progress = None
    for seed in args.seeds:
        for mode in args.modes:
            seeded(seed)
            policy = Policy(mode, device)
            module = DistributedDataParallel(policy, device_ids=[device.index], broadcast_buffers=False,
                                                  gradient_as_bucket_view=True, static_graph=True) if world > 1 else policy
            optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=.04)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_ratio)
            epochs = []
            on_count = sum(value.numel() for value in policy.adapt.parameters())
            name = f'vlm_adapt-{mode}-s{seed}'
            for epoch in range(1, args.epochs + 1):
                module.train()
                seeded(seed + epoch * 7919 + rank)
                order = torch.randperm(len(train.indices), device=device)
                epoch_start = time.monotonic()
                loss_sum = torch.zeros((), device=device)
                for step in range(steps_per_epoch):
                    ids = order[step*args.batch:(step+1)*args.batch]
                    if not len(ids):
                        raise ValueError('Empty rank or uneven gradient step')
                    batch = {key: value[ids] for key, value in train.fields.items()}
                    optimizer.zero_grad(set_to_none=True)
                    loss = module(batch, train.labels[ids], train.metrics[ids])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.)
                    optimizer.step()
                    scheduler.step()
                    loss_sum += loss.detach() * len(ids)
                torch.cuda.synchronize()
                train_seconds = time.monotonic() - epoch_start
                ranks = [None] * world
                local = (*evaluate(policy, tune, args.batch), loss_sum.item(), train_seconds)
                if world > 1:
                    dist.all_gather_object(ranks, local)
                else:
                    ranks[0] = local
                if rank == 0:
                    indices, actions, proxies = (np.concatenate([entry[i] for entry in ranks]) for i in range(3))
                    if not np.array_equal(np.sort(indices), np.arange(len(development_source.tokens))):
                        raise ValueError('Development coverage changed or a token was scored more than once')
                    means = proxies.mean(0, dtype=np.float64)
                    loss_mean = sum(entry[3] for entry in ranks) / len(training_source.tokens)
                    if not np.isfinite(loss_mean) or not np.isfinite(means).all():
                        raise ValueError('Nonfinite training or development outputs')
                    summary = {'name': name, 'epoch': epoch, 'historical_proxy_v1': means[0], 'historical_proxy_v2': means[1],
                               'train_loss': loss_mean, 'train_seconds_max_rank': max(entry[4] for entry in ranks)}
                    print(json.dumps(summary), flush=True)
                    epochs.append(summary)
                    if progress is not None:
                        progress(len(spec) * args.epochs + epoch, len(args.seeds) * len(args.modes) * args.epochs,
                                 'vlm_adapt_training')
                    if epoch == args.epochs:
                        order_dev = indices.argsort()
                        poses = policy.head.commands[torch.from_numpy(actions[order_dev]).to(device)].cpu().numpy()
                        np.savez(output / f'{name}.npz', token=np.asarray(development_source.tokens),
                                 poses=poses, action_id=actions[order_dev])
                        atomic_checkpoint(output / f'{name}.pt', {'model': policy.state_dict(), 'mode': mode,
                                          'seed': seed, 'epoch': epoch, 'head_config': asdict(policy.head.cfg),
                                          'train_panel_sha256': training_source.panel_sha256})
            if rank == 0:
                spec.append({'name': name, 'path': f'{name}.npz', 'interval': .1})
                atomic_json(output / f'{name}.json', {'epochs': epochs, 'adapter_parameters': on_count})
            del policy, optimizer, module
    if rank == 0:
        atomic_json(output / 'predictions.json', {'policies': spec})
        atomic_json(output / 'PASS.json', {'status': 'PASS', 'world': world, 'seeds': args.seeds, 'epochs': args.epochs,
                    'train_panel': args.train_panel, 'train_cache_panel': train_cache_panel,
                    'train_count': len(training_source.tokens), 'TRAIN_panel_sha256': training_source.panel_sha256,
                    'TUNE_dev_panel_sha256': development_source.panel_sha256, 'VLM_sha256': WEIGHT_SHA256,
                    'dev_count': len(development_source.tokens), 'selected_epoch': args.epochs,
                    'batch_per_rank': args.batch, 'lr': args.lr, 'modes': args.modes,
                    'training_seconds_measured_elapsed': time.monotonic()-started})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-panel', choices=('TRAIN', 'TRAIN-20k', 'TRAIN-4k'), default='TRAIN-4k')
    p.add_argument('--train-cache-panel', choices=('TRAIN', 'TRAIN-20k', 'TRAIN-4k'))
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch', type=int, default=4, help='Per-device batch; 16×4 matches the action head batch size 64')
    p.add_argument('--lr', type=float, default=4e-4)
    p.add_argument('--seeds', type=int, nargs='+', default=[1202, 1203, 1204])
    p.add_argument('--modes', nargs='+', choices=('frozen', 'post', 'vlm'), default=['frozen', 'post', 'vlm'])
    args = p.parse_args()
    torch.set_num_threads(1)
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl', device_id=device)
    try:
        run(args, rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
