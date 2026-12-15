"""Fit full NAVTRAIN spatial controls with bounded per-device observation storage."""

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

from action_head import HeadConfig
from pack_labels import atomic_json
from spatial_vlm_full_data import ObservationBank, PILOT_CACHE
from spatial_vlm_geometry import READ_MODES, SpatialGeometryHead
from spatial_vlm_head import SpatialFrame
from spatial_vlm_train import Population, evaluate
from tracking_geometry import SUPRIM_VOCAB_SHA256
from train_head import atomic_checkpoint, seeded
from vlm_adapt_data import Panel
from vlm_extract import file_digest
from vlm_prefix import TASK, WEIGHT_SHA256


class FullTrainingPopulation:
    def __init__(self, panel, bank, rank, world, device):
        if bank.source.tokens != panel.tokens or panel.split != 'TRAIN':
            raise ValueError('Full observations and TRAIN supervision must use the same row order')
        self.indices = panel.local_rows(world, rank)
        grid, calibration = bank.read(self.indices)
        self.grid = torch.from_numpy(grid).to(device)
        self.calibration = torch.from_numpy(calibration).to(device)
        prefix, aux = panel.baseline_features(self.indices)
        labels, metrics = panel.supervision(self.indices)
        self.prefix, self.aux, self.labels, self.metrics = (
            torch.from_numpy(x).to(device) for x in (prefix, aux, labels, metrics)
        )

    def frame(self, rows):
        return SpatialFrame(self.prefix[rows], self.grid[rows], self.calibration[rows])


def distributed_evaluation(model, dev, local_batch, group, world, leader):
    result = evaluate(model, dev, local_batch)
    results = [None] * world
    dist.all_gather_object(results, result, group=group)
    if not leader:
        return None
    indices, actions, values = (np.concatenate([item[i] for item in results]) for i in range(3))
    order = indices.argsort()
    if not np.array_equal(indices[order], np.arange(len(indices))):
        raise ValueError('TUNE-dev prediction coverage differs')
    return actions[order], values.mean(0, dtype=np.float64)


def save_predictions(path, model, actions, development, device):
    pending = path.with_suffix('.pending.npz')
    commands = model.commands[torch.as_tensor(actions, device=device)].cpu().numpy()
    np.savez(pending, token=np.asarray(development.tokens), action_id=actions, poses=commands)
    pending.replace(path)


def fit_seed(a, training, dev_source, train, dev, group, logical_rank, logical_world, mode, seed, device):
    leader = logical_rank == 0
    out = a.out / mode / f'seed-{seed}'
    out.mkdir(parents=True, exist_ok=True)
    batch = a.batch // logical_world
    expected_total = len(training.tokens)
    max_shard_length = math.ceil(expected_total / logical_world)
    per_epoch = math.ceil(max_shard_length / batch)
    total = per_epoch*a.epochs
    warmup = min(350, max(1,total//18))
    candidates = tuple(sorted({1, a.epochs} | {e for e in range(4,a.epochs+1,4)}))
    identity = {'mode':mode,'seed':seed,'train_sha256':training.panel_sha256,'dev_sha256':dev_source.panel_sha256,
                'train_count':expected_total,'dev_count':len(dev_source.tokens),'epochs':a.epochs,'batch':a.batch,
                'lr':a.lr,'local_world':logical_world,'candidates':list(candidates),'vlm_sha256':WEIGHT_SHA256,
                'vocabulary_sha256':SUPRIM_VOCAB_SHA256,
                'training_observations_sha256':file_digest(a.cache/'TRAIN'/'PASS.json'),
                'development_observations_sha256':file_digest(PILOT_CACHE/'TUNE-dev'/'PASS.json'),
                'geometry_lookup_sha256':file_digest(TASK/'cache/tracking-native-v22/TABLE.json')}
    remaining = expected_total - (per_epoch - 1)*a.batch

    def lr_ratio(step):
        if step < warmup:
            return (step + 1) / warmup
        return .08 + .92*.5*(1+math.cos(math.pi*(step-warmup)/max(1,total-warmup)))

    seeded(seed)
    cfg = HeadConfig()
    model = SpatialGeometryHead(cfg,TASK/'cache/cells256.npz',TASK/'cache/tracking-native-v22',
                                device,mode)
    parallel = DistributedDataParallel(model,device_ids=[device.index],process_group=group,
                                       broadcast_buffers=False, gradient_as_bucket_view=True, static_graph=True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.04)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer,lr_ratio)
    start = 1
    history = []
    resume = out/'resume.pt'
    if resume.exists():
        saved = torch.load(resume,map_location='cpu',weights_only=True)
        if saved['identity'] != identity:
            raise ValueError('Resumption would alter full fit identity')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule'])
        start = saved['epoch']+1
        history = saved['history']
        del saved
    for epoch in range(start,a.epochs+1):
        begin = time.monotonic()
        seeded(seed + epoch*7919 + logical_rank)
        parallel.train()
        order = torch.randperm(len(train.indices),device=device)
        loss_sum = torch.zeros((),device=device)
        for step in range(per_epoch):
            rows = order[step*batch:(step+1)*batch]
            if len(rows) == 0:
                raise ValueError('A distributed rank has no samples for the final training step')
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                raw_loss = parallel(train.frame(rows),train.aux[rows],train.labels[rows],train.metrics[rows])
            multiplier = 1. if step+1 < per_epoch else len(rows)*logical_world/remaining
            (raw_loss*multiplier).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            schedule.step()
            loss_sum += raw_loss.detach()*len(rows)
        dist.all_reduce(loss_sum,group=group)
        mean_loss = loss_sum.item()/expected_total
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f'Nonfinite loss at {mode}, seed {seed}, epoch {epoch}')
        if epoch in candidates:
            checked = distributed_evaluation(model,dev,batch,group,logical_world,leader)
            if leader:
                actions, means = checked
                if len(actions) != len(dev_source.tokens) or not np.isfinite(means).all():
                    raise ValueError('Invalid TUNE-dev coverage or fixed proxies')
                details = {'epoch':epoch,'v1':float(means[0]),'v2':float(means[1]),'loss':mean_loss}
                history.append(details)
                prediction = out/f'epoch-{epoch:03d}.npz'
                save_predictions(prediction,model,actions,dev_source,device)
                checkpoint = {'model':model.state_dict(),'mode':mode,'head_config':asdict(cfg),
                              'seed':seed,'epoch':epoch,'identity':identity}
                atomic_checkpoint(out/f'epoch-{epoch:03d}.pt',checkpoint)
                atomic_checkpoint(resume,checkpoint | {'optimizer':optimizer.state_dict(),
                                  'schedule':schedule.state_dict(),'history':history})
        if leader:
            progress_record = {'mode':mode,'seed':seed,'epoch':epoch,'total_epochs':a.epochs,
                               'wall_s':time.monotonic()-begin,'loss':mean_loss}
            print(json.dumps(progress_record),flush=True)
            atomic_json(a.out/mode/'PROGRESS.json',progress_record)
    if leader:
        if [r['epoch'] for r in history] != list(candidates):
            raise ValueError('Checkpoint selection panel was not completed')
        atomic_json(out/'PASS.json',{'status':'PASS','identity':identity,'history':history,
                    'parameters':sum(p.numel() for p in model.parameters()),
                    'peak_device_bytes_logical_rank_zero':torch.cuda.max_memory_allocated(device)})


def choose(a, modes):
    summaries = {}
    for mode in modes:
        for seed in a.seeds:
            root = a.out / mode / f'seed-{seed}'
            report = json.loads((root/'PASS.json').read_text())
            if report['status'] != 'PASS' or report['identity']['mode'] != mode or report['identity']['seed'] != seed:
                raise ValueError('A full control is missing its fitted receipt')
            summaries[mode,seed] = report
    schedule = sorted(set.intersection(*({x['epoch'] for x in r['history']} for r in summaries.values())))
    values = {}
    for epoch in schedule:
        values[epoch] = float(np.mean([
            .5*(p['v1']+p['v2']) for receipt in summaries.values() for p in receipt['history'] if p['epoch']==epoch
        ]))
    epoch = max(values,key=values.get)
    spec = []
    checkpoints = []
    contract = next(iter(summaries.values()))['identity']
    fields = ('train_sha256','dev_sha256','vlm_sha256','vocabulary_sha256','training_observations_sha256',
              'development_observations_sha256','geometry_lookup_sha256')
    if any(any(report['identity'][key] != contract[key] for key in fields) for report in summaries.values()):
        raise ValueError('Full controls used different input identities')
    for mode, seed in summaries:
        root = a.out / mode / f'seed-{seed}'
        trajectory = root/f'epoch-{epoch:03d}.npz'
        weights = root/f'epoch-{epoch:03d}.pt'
        path = str(trajectory.relative_to(a.out))
        spec.append({'name':f'spatial_vlm-{mode}-s{seed}','path':path,'interval':.1})
        checkpoints.append({'mode':mode,'seed':seed,'epoch':epoch,'weights':str(weights.relative_to(a.out)),
                            'weights_sha256':file_digest(weights),'predictions_sha256':file_digest(trajectory)})
    receipt = {'status':'PASS','modes':list(modes),'world':16,'seeds':a.seeds,'epochs':a.epochs,
               'selected_epoch':epoch,'selection':'mean of the two dev proxies across all paired arms and seeds',
               'proxy_by_epoch':values,'batch':a.batch,'lr':a.lr,'train_count':85813,'dev_count':1577,
               'shard_sampler':'fixed equal-sized log-ordered rank slices, per-epoch deterministic shuffle per rank',
               'inputs':{key:contract[key] for key in fields},'checkpoints':checkpoints}
    return receipt, spec


def swap_geometry(a, mode, epoch, development, dev, group, rank, world, device):
    other = 'command' if mode == 'projected' else 'projected'
    model = SpatialGeometryHead(HeadConfig(),TASK/'cache/cells256.npz',TASK/'cache/tracking-native-v22',
                                device,other)
    for seed in a.seeds:
        folder = a.out / mode / f'seed-{seed}'
        weight = folder / f'epoch-{epoch:03d}.pt'
        saved = torch.load(weight,map_location='cpu',weights_only=True)
        if saved['mode'] != mode or saved['seed'] != seed or saved['epoch'] != epoch:
            raise ValueError('Projection switch must use the selected, otherwise identical checkpoint')
        model.load_state_dict(saved['model'])
        result = distributed_evaluation(model,dev,a.batch//world,group,world,rank == 0)
        if rank == 0:
            actions, _ = result
            if len(actions) != len(development.tokens):
                raise ValueError('Projection switch population changed')
            save_predictions(folder/f'epoch-{epoch:03d}-as-{other}.npz',model,actions,development,device)


def publish(a, receipt, spec):
    if a.geometry_swap:
        swaps = []
        epoch = receipt['selected_epoch']
        for original, intervention in (('projected','command'),('command','projected')):
            for seed in a.seeds:
                path = Path(original)/f'seed-{seed}'/f'epoch-{epoch:03d}-as-{intervention}.npz'
                name = f'spatial_vlm-{original}-as-{intervention}-s{seed}'
                swaps.append({'name':name,'original':original,'intervention':intervention,'seed':seed,
                              'path':str(path),'predictions_sha256':file_digest(a.out/path)})
                spec.append({'name':name,'path':str(path),'interval':.1})
        receipt['geometry_swaps'] = swaps
    atomic_json(a.out/'predictions.json',{'policies':spec})
    atomic_json(a.out/'PASS.json',receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--modes',choices=READ_MODES,nargs='+',default=list(READ_MODES))
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--lr',type=float,default=4e-4)
    p.add_argument('--seeds',type=int,nargs='+',default=[1202,1203,1204])
    p.add_argument('--geometry-swap',action='store_true')
    a = p.parse_args()
    world = int(os.environ.get('WORLD_SIZE','0'))
    rank = int(os.environ.get('LOCAL_RANK','-1'))
    if world != 16 or not 0 <= rank < world or len(a.modes) not in (2,4) or len(set(a.modes)) != len(a.modes):
        raise ValueError('Launch paired modes on 16 devices in two or four equal groups')
    logical_world = world // len(a.modes)
    if a.batch % logical_world or len(set(a.seeds)) != len(a.seeds) or a.epochs < 1:
        raise ValueError('Invalid matched action-head optimizer budget')
    if a.geometry_swap and not {'command','projected'} <= set(a.modes):
        raise ValueError('Both calibrated geometries must be fitted before the checkpoint swap')
    logical_rank = rank % logical_world
    which = rank // logical_world
    mode = a.modes[which]
    torch.set_num_threads(1)
    device = torch.device('cuda',rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl',device_id=device)
    try:
        groups = [dist.new_group(list(range(begin,begin+logical_world)),backend='nccl')
                  for begin in range(0,world,logical_world)]
        train_source = Panel('TRAIN')
        dev_source = Panel('TUNE-dev')
        train = FullTrainingPopulation(train_source,ObservationBank(a.cache/'TRAIN','TRAIN'),
                                       logical_rank,logical_world,device)
        # Use the exact accepted 1,577-row pilot cache for model selection.
        dev = FullDevPopulation(dev_source,logical_rank,logical_world,device)
        for seed in a.seeds:
            fit_seed(a,train_source,dev_source,train,dev,groups[which],logical_rank,logical_world,mode,seed,device)
        dist.barrier()
        selection = torch.zeros(1,dtype=torch.int32,device=device)
        if rank == 0:
            receipt, spec = choose(a,a.modes)
            selection.fill_(receipt['selected_epoch'])
        dist.broadcast(selection,0)
        if a.geometry_swap and mode in ('projected','command'):
            swap_geometry(a,mode,int(selection.item()),dev_source,dev,groups[which],
                          logical_rank,logical_world,device)
        dist.barrier()
        if rank == 0:
            publish(a,receipt,spec)
        dist.barrier()
    finally:
        dist.destroy_process_group()


class FullDevPopulation(Population):
    def __init__(self, source, rank, world, device):
        from spatial_vlm_full_data import CACHE_WORLD
        from spatial_vlm_extract import read_rank
        from spatial_vlm import CALIB_SIZE, CHANNELS, GRID

        self.indices = source.local_rows(world,rank)
        where = {int(i):j for j,i in enumerate(self.indices)}
        grid = np.empty((len(self.indices),*GRID,CHANNELS),dtype=np.float16)
        calibration = np.empty((len(self.indices),CALIB_SIZE),dtype=np.float32)
        pending = set(where)
        for cache_rank in range(CACHE_WORLD):
            indices, cached, camera, _ = read_rank(PILOT_CACHE/'TUNE-dev',source,cache_rank,CACHE_WORLD)
            selected = [(j,where[i],i) for j,i in enumerate(indices) if i in where]
            if selected:
                src, dst, found = zip(*selected,strict=True)
                grid[list(dst)], calibration[list(dst)] = cached[list(src)], camera[list(src)]
                pending.difference_update(found)
        if pending:
            raise ValueError('Unsatisfied fixed TUNE-dev coverage')
        prefix, aux = source.baseline_features(self.indices)
        labels, metrics = source.supervision(self.indices)
        self.grid, self.calibration, self.prefix, self.aux, self.labels, self.metrics = (
            torch.from_numpy(x).to(device) for x in (grid,calibration,prefix,aux,labels,metrics)
        )


if __name__ == '__main__':
    main()
