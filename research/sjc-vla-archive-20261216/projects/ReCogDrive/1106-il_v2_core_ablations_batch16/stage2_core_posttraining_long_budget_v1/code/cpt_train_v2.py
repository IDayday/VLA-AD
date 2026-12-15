"""v2: attempt-scoped immutable recovery receipts, unchanged native updates.
Native 16-card long courses, global64, atomic full-state resumable checkpoints.

Each queue job advances to a declared absolute update; no scheduler or RNG reset.
Overflow is synchronized across ranks and retried on the identical data/random draw.
"""
from cpt_common_v1 import *
import argparse, concurrent.futures, contextlib, math, multiprocessing, random, socket, subprocess


def rank(a):
    setup(f'train/{a.experiment}/{a.scope}/{a.rank}')
    import torch
    import numpy as np
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from cpt_model_v1 import Model, Reader
    from cpt_schedule_v1 import epoch_batches, lr_factor
    from cpt_reward_v1 import reward_init
    cfg = read(ROOT / 'configs' / (a.experiment + '.json'))
    assert a.world in (1, 16) and (a.scope != 'formal' or a.world == 16)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED + a.rank)
    np.random.seed(SEED + a.rank)
    random.seed(SEED + a.rank)
    if a.world > 1:
        dist.init_process_group('nccl', rank=a.rank, world_size=a.world, timeout=datetime.timedelta(minutes=45))
    run = ROOT / 'runs' / a.experiment / a.scope
    run.mkdir(parents=True, exist_ok=True)
    attempt_key=os.environ.get('COMPUTE_POOL_TASK_ID',os.environ.get('COMPUTE_POOL_RUN_DIR',str(os.getpid()))).split('/')[-1]
    attempt=run/'attempts'/attempt_key
    attempt.mkdir(parents=True,exist_ok=True)
    target = a.target_update
    suffix = f'U{target:08d}'
    assert not (run / (suffix + '_COMPLETE.json')).exists()
    data = read(ROOT / 'manifests/DATA_V1.json')
    reader = Reader()
    reward_context = concurrent.futures.ProcessPoolExecutor(cfg['reward_processes_per_rank'], mp_context=multiprocessing.get_context('spawn'), initializer=reward_init) if cfg['kind'] == 'GRPO' else contextlib.nullcontext(None)
    with reward_context as rewards:
        model = Model(cfg, rewards)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(model.optimizer_groups(), betas=tuple(cfg['betas']), weight_decay=cfg['weight_decay'])
        scaler = torch.cuda.amp.GradScaler(init_scale=128.)
        current, previous, inherited_seconds = 0, None, 0.
        if a.resume:
            previous = Path(a.resume)
        elif (run / 'LATEST.json').exists():
            previous = Path(read(run / 'LATEST.json')['weights']['path'])
        if previous:
            state = torch.load(previous, map_location='cpu', weights_only=False, mmap=True)
            assert state['config'] == cfg and state['world'] == a.world
            model.restore_actor(state['actor'])
            opt.load_state_dict(state['optimizer'])
            scaler.load_state_dict(state['scaler'])
            current = state['completed_updates']
            rng = state['rank_rng'][a.rank]
            torch.set_rng_state(rng['torch'])
            torch.cuda.set_rng_state(rng['cuda'])
            np.random.set_state(rng['numpy'])
            random.setstate(rng['python'])
            inherited_seconds = state['cumulative_training_seconds']
            del state
        assert current < target
        ddp = DDP(model, device_ids=[0], broadcast_buffers=False) if a.world > 1 else model
        model.frozen = [(p, p._version) for p, _ in model.frozen]
        model.verify()
        model.train()
        named = dict(model.named_parameters())
        probe_names = [n for n, p in named.items() if p.requires_grad]
        probes = list(dict.fromkeys([probe_names[0], probe_names[len(probe_names)//2], probe_names[-1],
                                    next(n for n in probe_names if n.startswith('head.feature_encoder.'))]))
        language = [n for n in probe_names if n.startswith('backbone.')]
        if language:
            probes = list(dict.fromkeys(probes + [language[0], language[len(language)//2], language[-1]]))
        prefix_probes = {n:named[n].detach().clone() for n in probes}
        if a.rank == 0:
            save(attempt / (suffix + '_INITIALIZATION.json'), dict(status='CPT_NATIVE_INITIALIZATION', time=stamp(),
                 world=a.world, config=cfg, target_updates=target, inherited_updates=current, parent=ref(previous) if previous else None,
                 manifest=model.manifest, original_IL=ref(IL/'resources/MODEL.json'), engineering_only=a.scope!='formal'))
        start, starting_update = time.monotonic(), current
        attempts, skipped, trace = 0, 0, []
        epoch_list, cached_epoch = None, None
        B = cfg['global_batch']
        assert B % a.world == 0
        local_count = B // a.world
        micro = cfg['microbatch']
        assert local_count % micro == 0
        accumulation = local_count // micro
        hard_tokens = {data['real'][i]['token'] for i in data['hard_offsets']}
        exposures, actual_hard, hard_origin, natural_padding = 0, 0, 0, 0
        exposed = []

        def rows_for(update):
            nonlocal cached_epoch, epoch_list
            epoch, offset = divmod(update, cfg['updates_per_epoch'])
            if cached_epoch != epoch:
                epoch_list = list(epoch_batches(cfg, data, epoch))
                cached_epoch = epoch
            rows = epoch_list[offset][a.rank::a.world]
            return [rows[j:j+micro] for j in range(0, local_count, micro)]

        def load(update):
            rows = rows_for(update)
            return [(rr, reader.batch(rr, language=cfg['kind']=='SFT')) for rr in rows]

        def checkpoint(update, formal_endpoint=False):
            model.verify(full_reference=True)
            rng = dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())
            states = [None] * a.world
            if a.world > 1:
                dist.all_gather_object(states, rng)
            else:
                states = [rng]
            probe_hash = hashlib.sha256()
            for n in probes:
                probe_hash.update(n.encode())
                probe_hash.update(named[n].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            hashes = [None] * a.world
            if a.world > 1:
                dist.all_gather_object(hashes, probe_hash.hexdigest())
            else:
                hashes = [probe_hash.hexdigest()]
            assert len(set(hashes)) == 1, hashes
            target_file = run / 'checkpoints' / f'U{update:08d}_{attempt_key}.pt'
            if a.rank == 0:
                assert not target_file.exists()
                target_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = target_file.with_suffix('.tmp')
                actor = model.actor_state()
                state = dict(actor=actor, optimizer=opt.state_dict(), scaler=scaler.state_dict(), rank_rng=states,
                             config=cfg, world=a.world, completed_updates=update,
                             epoch_completed=update//cfg['updates_per_epoch'], next_epoch_offset=update%cfg['updates_per_epoch'],
                             scheduler=dict(global_update=update, next_factor=lr_factor(cfg, update)),
                             cumulative_training_seconds=inherited_seconds+time.monotonic()-start,
                             sampling=dict(seed=cfg['seed'], epoch=cached_epoch, deterministic_cursor=update),
                             synchronized_probe_digest=hashes[0], formal_endpoint=formal_endpoint)
                torch.save(state, tmp)
                os.link(tmp, target_file)
                tmp.unlink()
                saved = ref(target_file)
                save(run / 'LATEST.json', dict(weights=saved, completed_updates=update, time=stamp()), replace=True)
                save(run / 'checkpoints' / f'U{update:08d}_{attempt_key}.json', dict(status='COMPLETE_CPT_FULL_RECOVERY_STATE',
                     weights=saved, completed_updates=update, formal_endpoint=formal_endpoint,
                     all_rank_probes_equal=True, world=a.world, seconds=time.monotonic()-start))
                del actor, state
            if a.world > 1:
                dist.barrier()
            return target_file

        with concurrent.futures.ThreadPoolExecutor(1) as prefetch:
            pending = prefetch.submit(load, current)
            while current < target:
                batch = pending.result()
                if current + 1 < target:
                    pending = prefetch.submit(load, current+1)
                factor = lr_factor(cfg, current)
                for group in opt.param_groups:
                    group['lr'] = group['initial_lr'] * factor
                state_before = dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
                for retry in range(12):
                    attempts += 1
                    if retry:
                        torch.set_rng_state(state_before['torch'])
                        torch.cuda.set_rng_state(state_before['cuda'])
                    opt.zero_grad(set_to_none=True)
                    logs = []
                    for j, (rows, item) in enumerate(batch):
                        context = ddp.no_sync() if a.world > 1 and j+1 < accumulation else contextlib.nullcontext()
                        with context:
                            loss = ddp(item)
                            finite_loss = torch.tensor(int(bool(torch.isfinite(loss))), device='cuda')
                            if a.world > 1:
                                dist.all_reduce(finite_loss, op=dist.ReduceOp.MIN)
                            assert finite_loss.item() == 1, ('Nonfinite native loss', current, a.rank)
                            scaler.scale(loss/accumulation).backward()
                        logs.append(dict(loss=float(loss.detach()), **model.details))
                    scaler.unscale_(opt)
                    gradient = float(torch.nn.utils.clip_grad_norm_(params, cfg['gradient_clip'], error_if_nonfinite=False))
                    finite = torch.tensor(int(math.isfinite(gradient)), device='cuda')
                    if a.world > 1:
                        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                    if finite.item():
                        probe_gradients = {n: float(named[n].grad.float().norm()) if named[n].grad is not None else None for n in probes}
                        assert all(v is not None and math.isfinite(v) for v in probe_gradients.values()), probe_gradients
                        before = {n: named[n].detach().clone() for n in probes} if current==starting_update else None
                        scaler.step(opt)
                        scaler.update()
                        break
                    skipped += 1
                    old = scaler.get_scale()
                    scaler.update(new_scale=old/2)
                    save(run / 'overflow' / f'{suffix}_rank{a.rank:02d}_U{current:08d}_R{retry:02d}.json',
                         dict(time=stamp(), synchronized_no_update=True, scale_before=old, scale_after=scaler.get_scale(), global_update=current))
                else:
                    raise RuntimeError(('Repeated nonfinite gradients', current))
                current += 1
                for rows, _ in batch:
                    for row in rows:
                        exposures += 1
                        actual_hard += int(row['token'] in hard_tokens)
                        hard_origin += int(row['sampling_origin']=='HARD')
                        natural_padding += int(row['epoch_padding'])
                        exposed.append((row['global_index'], int(row['sampling_origin']=='HARD'), int(row['epoch_padding'])))
                model.verify()
                record = dict(time=stamp(), update=current, target=target, loss=sum(v['loss'] for v in logs)/len(logs),
                              gradient=gradient, probe_gradients=probe_gradients, lr_factor=factor,
                              lrs={g['name']:g['lr'] for g in opt.param_groups},
                              scaler=scaler.get_scale(), AMP_retries=retry, seconds=time.monotonic()-start,
                              native_details=logs)
                if before is not None:
                    changes = {n:float((named[n].detach()-v).abs().max()) for n,v in before.items()}
                    # At the first warmup update a near-unit norm can legitimately
                    # round below one FP32 ulp. Check cumulative changes at the gate.
                    assert any(v>0 for v in changes.values()),changes
                    save(attempt/f'{suffix}_rank{a.rank:02d}_FIRST_UPDATE.json',dict(record,parameter_changes=changes))
                if a.rank==0 and (current%10==0 or current==starting_update+1 or current==target):
                    trace.append(record)
                    save(run/'LIVE.json',dict(status='TRAINING_CPT_NATIVE',experiment=a.experiment,completed=current,total=target,**record),replace=True)
                    progress(current,target,'cpt_'+a.experiment+'_'+suffix)
                    print('CPT_UPDATE',a.experiment,current,record['loss'],gradient,factor,flush=True)
                if current%cfg['checkpoint_updates']==0 and current<target:
                    checkpoint(current)
                del batch,loss
        final = checkpoint(current, formal_endpoint=True)
        exposure_path=attempt/'exposures'/f'{suffix}_rank{a.rank:02d}.npy'
        exposure_path.parent.mkdir(parents=True,exist_ok=True)
        assert not exposure_path.exists()
        with exposure_path.open('xb') as f:
            np.save(f,np.asarray(exposed,np.int64))
        stats=dict(status='COMPLETE_CPT_RANK',rank=a.rank,world=a.world,training_seconds=time.monotonic()-start,
                   effective_updates=current-starting_update,attempted_updates=attempts,AMP_skipped_attempts=skipped,
                   exposures=exposures,hard_actual=actual_hard,hard_origin=hard_origin,natural_padding=natural_padding,
                   exposure_file=ref(exposure_path),unique_scenes=len({r[0] for r in exposed}),
                   peak_GiB=torch.cuda.max_memory_allocated()/2**30,device=torch.cuda.get_device_name(0),
                   cumulative_probe_changes={n:float((named[n].detach()-v).abs().max()) for n,v in prefix_probes.items()})
        save(attempt/f'{suffix}_rank{a.rank:02d}_FINAL.json',stats)
        if a.world>1:
            dist.barrier()
        if a.rank==0:
            all_stats=[read(attempt/f'{suffix}_rank{j:02d}_FINAL.json') for j in range(a.world)]
            save(run/(suffix+'_COMPLETE.json'),dict(status='COMPLETE_CPT_NATIVE_TRAINING_CHUNK',experiment=a.experiment,
                  config=ref(ROOT/'configs'/(a.experiment+'.json')),completed_updates=current,initial_updates=starting_update,
                  actual_updates=current-starting_update,world=a.world,weights=ref(final),rank_statistics=all_stats,
                  trace=trace,engineering_only=a.scope!='formal',full_TUNE_required=True))
    if a.world>1:
        dist.destroy_process_group()


def pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(devices)==16
    folder=ROOT/'launches'/a.experiment/a.scope/f'U{a.target_update:08d}'/os.environ.get('COMPUTE_POOL_TASK_ID',str(os.getpid()))
    folder.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    children=[]
    for k,device in enumerate(devices):
        log=(folder/f'rank{k:02d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'rank','--experiment',a.experiment,'--scope',a.scope,
             '--target-update',str(a.target_update),'--rank',str(k),'--world','16']
        if a.resume:
            cmd+=['--resume',a.resume]
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port)))
        children.append((child,log,k))
    errors=[]
    while any(child.poll() is None for child,_,_ in children):
        path=ROOT/'runs'/a.experiment/a.scope/'LIVE.json'
        if path.exists():
            d=read(path)
            if d.get('target')==a.target_update:
                progress(d['completed'],d['total'],'cpt_'+a.experiment+f'_U{a.target_update:08d}')
        time.sleep(10)
    for child,log,k in children:
        rc=child.wait()
        log.close()
        if rc:
            errors.append(dict(rank=k,returncode=rc))
    assert not errors,errors
    proof=read(ROOT/'runs'/a.experiment/a.scope/f'U{a.target_update:08d}_COMPLETE.json')
    assert proof['world']==16 and proof['completed_updates']==a.target_update


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['rank','pool'])
    p.add_argument('--experiment',required=True)
    p.add_argument('--scope',default='formal')
    p.add_argument('--target-update',type=int,required=True)
    p.add_argument('--resume',default='')
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--world',type=int,default=1)
    a=p.parse_args()
    rank(a) if a.mode=='rank' else pool(a)
