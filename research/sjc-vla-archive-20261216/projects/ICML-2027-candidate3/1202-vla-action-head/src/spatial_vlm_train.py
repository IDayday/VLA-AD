"""Train three visual sampling controls with identical public-action supervision."""

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from action_head import HeadConfig, utility_labels
from pack_labels import atomic_json
from spatial_vlm import CALIB_SIZE, CHANNELS, GRID
from spatial_vlm_extract import read_rank
from spatial_vlm_head import MODES, SpatialActionHead, SpatialFrame
from train_head import atomic_checkpoint, seeded
from vlm_adapt_data import Panel
from vlm_prefix import TASK, WEIGHT_SHA256


class Population:
    def __init__(self, panel, cache_panel, root, rank, world, device):
        self.indices = panel.local_rows(world, rank)
        if panel.panel_sha256 == cache_panel.panel_sha256:
            _, grid, calibration, _ = read_rank(root, panel, rank, world)
        else:
            if (panel.split != 'TRAIN' or cache_panel.split != 'TRAIN'
                    or cache_panel.tokens[:len(panel.tokens)] != panel.tokens):
                raise ValueError('Only a verified nested TRAIN subset can reuse a shared cache')
            lookup = {index: offset for offset, index in enumerate(self.indices)}
            missing = set(lookup)
            grid = np.empty((len(self.indices), *GRID, CHANNELS), dtype=np.float16)
            calibration = np.empty((len(self.indices), CALIB_SIZE), dtype=np.float32)
            for cache_rank in range(world):
                rows, feature, params, _ = read_rank(root, cache_panel, cache_rank, world)
                membership = [(i, lookup[index]) for i, index in enumerate(rows) if index in lookup]
                if membership:
                    src, dst = zip(*membership, strict=True)
                    grid[list(dst)], calibration[list(dst)] = feature[list(src)], params[list(src)]
                    missing.difference_update(rows[list(src)])
            if missing:
                raise ValueError('Missing nested observation rows')
        prefix, aux = panel.baseline_features(self.indices)
        labels, metrics = panel.supervision(self.indices)
        self.prefix, self.grid, self.calibration, self.aux, self.labels, self.metrics = (
            torch.from_numpy(x).to(device) for x in (prefix, grid, calibration, aux, labels, metrics)
        )

    def frame(self, rows):
        return SpatialFrame(self.prefix[rows], self.grid[rows], self.calibration[rows])


@torch.no_grad()
def evaluate(model, pop, batch):
    model.eval()
    indices, ids, values = [], [], []
    for start in range(0, len(pop.indices), batch):
        chunks = slice(start, start + batch)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            actions, _ = model.decide(pop.frame(chunks), pop.aux[chunks])
        metrics = pop.metrics[chunks].transpose(1, 2)
        chosen = metrics[torch.arange(len(actions), device=actions.device), actions].float() / 250.
        ids.extend(actions.tolist())
        indices.extend(pop.indices[chunks].tolist())
        values.extend(utility_labels(chosen).tolist())
    return indices, ids, values


def fit(a, rank, world, device):
    training = Panel(a.train_panel)
    development = Panel('TUNE-dev')
    if {row['session'] for row in training.rows} & {row['session'] for row in development.rows}:
        raise ValueError('Expected disjoint recording sessions')
    cache_name = a.train_cache_panel or a.train_panel
    cache_panel = training if cache_name == a.train_panel else Panel(cache_name)
    train = Population(training, cache_panel, a.cache / cache_name, rank, world, device)
    dev = Population(development, development, a.cache / 'TUNE-dev', rank, world, device)
    steps_per_epoch = math.ceil(math.ceil(len(training.tokens) / world) / a.batch)
    total = steps_per_epoch * a.epochs
    warmup = min(350, max(1, total // 18))

    def lr_ratio(step):
        if step < warmup:
            return (step + 1) / warmup
        return .08 + .92 * .5 * (1 + math.cos(math.pi * (step-warmup) / max(1, total-warmup)))

    spec = []
    wall_start = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    progress = None
    stages = len(a.seeds)*len(MODES)*a.epochs
    if rank == 0 and 'COMPUTE_POOL_RUN_DIR' in os.environ:
        sys.path.insert(0, '/mnt/workspace/compute-pool')
        from poollib.monitor import progress
        progress(0, stages, 'spatial_vlm_training')
    for seed in a.seeds:
        for mode in MODES:
            seeded(seed)
            cfg = HeadConfig()
            model = SpatialActionHead(cfg, TASK / 'cache/cells256.npz', TASK / 'cache/tracking-native-v22', device, mode)
            parallel = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False,
                                               gradient_as_bucket_view=True, static_graph=True) if world > 1 else model
            optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.04)
            schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_ratio)
            name = f'spatial_vlm-{mode}-s{seed}'
            history = []
            for epoch in range(1, a.epochs+1):
                seeded(seed + epoch*7919 + rank)
                parallel.train()
                order = torch.randperm(len(train.indices), device=device)
                start = time.monotonic()
                summed = torch.zeros((), device=device)
                for i in range(steps_per_epoch):
                    ix = order[i*a.batch:(i+1)*a.batch]
                    if not len(ix):
                        raise ValueError('Distributed training rank has an empty step')
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        loss = parallel(train.frame(ix), train.aux[ix], train.labels[ix], train.metrics[ix])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                    optimizer.step()
                    schedule.step()
                    summed += loss.detach()*len(ix)
                loss_sum = summed.item()
                elapsed = time.monotonic() - start
                result = (*evaluate(model, dev, a.batch), loss_sum, elapsed)
                batches = [None] * world
                if world == 1:
                    batches[0] = result
                else:
                    dist.all_gather_object(batches, result)
                if rank == 0:
                    tokens, actions, scores = (np.concatenate([b[i] for b in batches]) for i in range(3))
                    if not np.array_equal(np.sort(tokens), np.arange(len(development.tokens))):
                        raise ValueError('Development split coverage changed')
                    mean = scores.mean(0)
                    loss = sum(b[3] for b in batches) / len(training.tokens)
                    if not np.isfinite(mean).all() or not np.isfinite(loss):
                        raise ValueError(f'Nonfinite objective or score in {name}')
                    stats = {'name':name,'epoch':epoch,'train_loss':loss,'proxy_v1':mean[0],'proxy_v2':mean[1],
                             'max_rank_train_seconds':max(b[4] for b in batches)}
                    history.append(stats)
                    print(json.dumps(stats),flush=True)
                    if progress is not None:
                        progress(len(spec)*a.epochs+epoch, stages, 'spatial_vlm_training')
            if rank == 0:
                sorted_ids = actions[tokens.argsort()]
                saved = a.out / f'{name}.npz'
                np.savez(saved, token=np.asarray(development.tokens), action_id=sorted_ids,
                         poses=model.commands[torch.as_tensor(sorted_ids,device=device)].cpu().numpy())
                atomic_checkpoint(a.out / f'{name}.pt', {'model':model.state_dict(),'cfg':asdict(cfg),'seed':seed,
                                  'mode':mode,'epoch':a.epochs,'weights_sha256':WEIGHT_SHA256})
                atomic_json(a.out / f'{name}.json', {'name':name,'history':history,
                            'parameters':sum(p.numel() for p in model.parameters())})
                spec.append({'name':name,'path':saved.name,'interval':.1})
            del model, parallel, optimizer, schedule
    if rank == 0:
        atomic_json(a.out / 'predictions.json', {'policies':spec})
        atomic_json(a.out / 'PASS.json', {'status':'PASS','world':world,'train_panel':a.train_panel,
                    'train_cache_panel':cache_name,'train_count':len(training.tokens), 'dev_count':len(development.tokens),
                    'train_panel_sha256':training.panel_sha256,'dev_panel_sha256':development.panel_sha256,
                    'seeds':a.seeds,'modes':list(MODES),'batch_per_rank':a.batch,'epochs':a.epochs,
                    'lr':a.lr,'seconds':time.monotonic()-wall_start})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--train-panel',choices=('TRAIN','TRAIN-20k','TRAIN-4k'),default='TRAIN-4k')
    p.add_argument('--train-cache-panel',choices=('TRAIN','TRAIN-20k','TRAIN-4k'))
    p.add_argument('--seeds',type=int,nargs='+',default=[1202,1203,1204])
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--lr',type=float,default=4e-4)
    a = p.parse_args()
    torch.set_num_threads(1)
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl', device_id=device)
    try:
        fit(a,rank,world,device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
