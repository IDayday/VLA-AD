"""F-only training, native initialization and full natural four-epoch recipe.

All full-TUNE choice/EC evaluations are separate jobs; no rank waits for a
rank-zero-only validation pass. Original G/A and every expert remain frozen.
"""
from vis_common_v1 import *
import argparse
import math
import resource
import time
from concurrent.futures import ThreadPoolExecutor


def digest(module):
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(a):
    setup('F_' + a.mode + '_' + str(a.rank))
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from b8s2_model_v1 import native_parts
    from vis_model_v1 import Joint
    from vis_data_v2 import FixedData
    cfg = read(ROOT / 'configs' / (a.mode + '.json'))
    torch.set_num_threads(1); torch.cuda.set_device(0); torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter(); cpu = time.process_time()
    folder = Path(cfg['workflow_root']) / 'F' / a.scope
    assert not (folder / f'rank{a.rank:02d}_COST.json').exists()
    folder.mkdir(parents=True, exist_ok=True)
    parts, _ = native_parts(); parts.cuda().eval().requires_grad_(False)
    frozen = {k: digest(parts[k]) for k in ['position', 'ego']}
    original = {k: digest(parts[k]) for k in ['attention', 'heads']}
    data = FixedData(parts, cfg, engineering=bool(a.steps))
    module = Joint(parts, a.mode).cuda()
    assert original == {k: digest(parts[k]) for k in original}
    if a.world > 1:
        dist.init_process_group('nccl', rank=a.rank, world_size=a.world)
        model = DDP(module, device_ids=[0], broadcast_buffers=False)
    else:
        model = module
    optimizer = torch.optim.AdamW(module.optimizer_groups(cfg), weight_decay=cfg['weight_decay'])
    parameters = [p for p in module.parameters() if p.requires_grad]
    nominal = sum(p.numel() for p in parameters)
    adapter_parameters = sum(p.numel() for p in module.adapter.parameters()) if module.adapter else 0
    assert nominal == 5800966 + adapter_parameters
    epochs = 1 if a.steps else 4
    setup_wall = time.perf_counter() - start
    init = dict(status='INITIALIZED_NATIVE_VISUAL_F_ONLY', time=stamp(), mode=a.mode,
        config=ref(ROOT / 'configs' / (a.mode + '.json')), source=cfg['source_manifest'],
        original_F_hashes=original, frozen_hashes=frozen, seed=cfg['seed'],
        nominal_trainable_parameters=nominal, new_adapter_parameters=adapter_parameters,
        F_resident_parameters=sum(p.numel() for p in parts.parameters()) + adapter_parameters,
        no_historical_learned_F_initialization=True, no_A_or_G_or_expert_training=True,
        data_scenes=85813, source_pair_scale=data.pair_scale, world=a.world,
        scope=a.scope, engineering_only=bool(a.steps), original_attention_dropout_kept_in_eval=True)
    if a.rank == 0:
        save(folder / 'INITIALIZATION.json', init)
    updates = valid_total = executed_total = 0
    costs = []

    def checkpoint(epoch):
        if a.world > 1:
            dist.barrier()
        own_digest = digest(module)
        values = [None] * a.world
        if a.world > 1:
            dist.all_gather_object(values, own_digest)
        else:
            values = [own_digest]
        assert len(set(values)) == 1
        save(folder / f'epoch{epoch}/rank{a.rank:02d}_FINAL.json', dict(
            time=stamp(), rank=a.rank, weights_sha256=own_digest, updated=updates,
            valid_local_exposures=valid_total, executed_local_exposures=executed_total))
        if a.rank == 0:
            path = folder / f'epoch{epoch}/weights.pt'
            path.parent.mkdir(parents=True, exist_ok=True)
            assert not path.exists()
            tmp = path.with_suffix('.tmp')
            torch.save(dict(attention={k: v.detach().cpu() for k, v in module.attention.state_dict().items()},
                heads={k: v.detach().cpu() for k, v in module.heads.state_dict().items()},
                scene_adapter=None if module.adapter is None else {k: v.detach().cpu() for k, v in module.adapter.state_dict().items()},
                optimizer=optimizer.state_dict(), config=cfg, epoch=epoch, updates=updates,
                initialization=init), tmp)
            os.link(tmp, path); tmp.unlink()
            save(folder / f'epoch{epoch}/COMPLETE.json', dict(status='PASS_VISUAL_F_EPOCH_WEIGHT',
                time=stamp(), epoch=epoch, world=a.world, all_rank_weights_equal=True,
                weights=ref(path), engineering_only=bool(a.steps)))
        if a.world > 1:
            dist.barrier()

    checkpoint(0)
    total_schedule = 4 * 1341
    for epoch in range(1, epochs + 1):
        order = data.train[np.random.default_rng(cfg['seed'] + epoch).permutation(len(data.train))]
        if a.steps:
            order = order[:64*a.steps]
        batches = [order[j:j+64] for j in range(0, len(order), 64)]

        def fetch(rows):
            padded_size = math.ceil(len(rows)/a.world)*a.world
            local = np.r_[rows, np.repeat(rows[0], padded_size-len(rows))][a.rank::a.world]
            valid = np.arange(len(local))*a.world+a.rank < len(rows)
            scene = data.source_scene(local)
            return local, valid, scene

        torch.cuda.synchronize(); before = time.perf_counter()
        first_valid, first_executed = valid_total, executed_total
        with ThreadPoolExecutor(1) as prefetch:
            pending = prefetch.submit(fetch, batches[0])
            for step, rows in enumerate(batches):
                local, valid, scene = pending.result()
                if step+1 < len(batches):
                    pending = prefetch.submit(fetch, batches[step+1])
                if scene is not None:
                    scene = scene.cuda(non_blocking=True)
                ii = torch.as_tensor(local, device='cuda')
                optimizer.zero_grad(set_to_none=True)
                logits, scores = model(data.queries[ii], data.ego[ii], scene)
                loss_sum, component, ranking = data.loss(logits, scores, local, valid)
                loss = loss_sum * a.world / len(rows)
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(parameters, cfg['gradient_clip'], error_if_nonfinite=True)
                lr = cfg['heads_lr'] * (.1 + .9*.5*(1+math.cos(math.pi*((epoch-1)*1341+step)/total_schedule)))
                for group in optimizer.param_groups:
                    group['lr'] = lr * group['ratio']
                if step == 0:
                    activity = [dict(name=n, parameters=p.numel(), gradient_nonzero=bool(p.grad is not None and p.grad.detach().abs().max() > 0))
                        for n, p in module.named_parameters() if p.requires_grad]
                    save(folder / f'epoch{epoch}/rank{a.rank:02d}_EXPOSURE.json', dict(indices=local.tolist(), valid=valid.tolist(),
                        gradient_activity=activity, nominal_trainable_parameters=nominal,
                        parameters_with_nonzero_gradient=sum(v['parameters'] for v in activity if v['gradient_nonzero'])))
                optimizer.step(); updates += 1
                valid_total += int(valid.sum()); executed_total += len(local)
                if a.rank == 0 and (step == 0 or (step+1) % 100 == 0):
                    save(folder / 'LIVE.json', dict(time=stamp(), mode=a.mode, epoch=epoch, step=step+1,
                        updates=updates, total=(a.steps or 1341)*epochs, loss=float(loss),
                        component=float(component), ranking=float(ranking), gradient=float(gradient), lr=lr), replace=True)
                    progress(updates, (a.steps or 1341)*epochs, 'VIS_F_four_epoch_training')
        torch.cuda.synchronize(); elapsed = time.perf_counter()-before
        costs.append(dict(epoch=epoch, loop_wall_seconds=elapsed, global_updates=len(batches),
            global_valid_exposures=len(order), local_valid_exposures=valid_total-first_valid,
            local_executed_exposures=executed_total-first_executed))
        assert frozen == {k: digest(parts[k]) for k in frozen}
        checkpoint(epoch)
    torch.cuda.synchronize()
    save(folder / f'rank{a.rank:02d}_COST.json', dict(status='PASS_VISUAL_F_RANK_TRAINING_COST', time=stamp(),
        rank=a.rank, world=a.world, mode=a.mode, updates=updates, valid_local_exposures=valid_total,
        executed_local_exposures=executed_total, setup_wall_seconds=setup_wall,
        wall_seconds=time.perf_counter()-start, CPU_seconds=time.process_time()-cpu,
        epoch_metrics=costs, peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(), peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        nominal_trainable_parameters=nominal, adapter_parameters=adapter_parameters,
        F_resident_parameters=init['F_resident_parameters'], engineering_only=bool(a.steps),
        actual_loop_and_setup_costs_separate=True, validation_and_final_evaluation_separate=True))
    if a.world > 1:
        dist.barrier(); dist.destroy_process_group()
    if a.rank == 0:
        print('VISUAL_F_TRAINING_COMPLETE', a.mode, updates, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['NO_DINO', 'REUSE_RCD'], required=True)
    p.add_argument('--scope', default='formal'); p.add_argument('--steps', type=int, default=0)
    p.add_argument('--rank', type=int, default=0); p.add_argument('--world', type=int, default=1)
    run(p.parse_args())
