"""Score all 33 latent summaries jointly; actual G is not called here."""
from b21_native_setup_v1 import *
import argparse,subprocess,resource


def destination(cfg,a):
    return Path(cfg['workflow_root'])/'F_choices'/a.population/('engineering_'+a.tag if a.engineering else 'formal')


def epochs_for(cfg,a):
    if a.engineering:return [int(v) for v in a.epochs.split(',')]
    if a.population=='TUNE':return list(range(5))
    frozen=read(Path(cfg['workflow_root'])/'F_FROZEN_SELECTION.json');assert frozen['uses_TEST'] is False
    return [frozen['epoch']]


def worker(a):
    native_setup('F_choices/'+a.population+'/'+str(a.rank),'drivor')
    import torch,numpy as np
    from b8s2_model_v1 import native_parts,KEYS
    from b21_F_train_v2 import proxy
    from b21_pair_worker_v2 import artifact
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.perf_counter();cpu=time.process_time();cfg=read(a.config);epochs=epochs_for(cfg,a)
    meta=read(NV/'resources/DATA.json');ids=np.asarray(meta['indices'][a.population],np.int64)
    if a.limit:assert a.engineering;ids=ids[:a.limit]
    chunks=[ids[j:j+128] for j in range(0,len(ids),128)][a.rank::a.world]
    target=destination(cfg,a)/'workers'/f'rank{a.rank:02d}';target.mkdir(parents=True,exist_ok=False)
    prediction_population='TEST' if a.population=='TEST' else 'TRAIN_TUNE'
    prediction=read(Path(a.prediction) if a.prediction else Path(cfg['workflow_root'])/'predictions'/cfg['name']/prediction_population/'COMPLETE.json')
    pack=np.load(prediction['result']['path']);all_values=pack['trajectories'];lookup={int(i):j for j,i in enumerate(pack['indices'])}
    prefix=read(a.scene_prefix or ROOT/'shared_prefix/scenes_v1/COMPLETE.json')
    scene=np.load(prefix['scene'],mmap_mode='r');ego=np.load(prefix['ego'],mmap_mode='r')
    parts,_=native_parts();parts.cuda().eval().requires_grad_(False)
    weight_root=Path(a.weights_root) if a.weights_root else Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal'
    if not a.engineering:assert weight_root.resolve().is_relative_to(ROOT/cfg['name'].removeprefix('B21_'))
    values=[];weights=[];selected=np.concatenate(chunks) if chunks else np.empty(0,np.int64)
    with torch.inference_mode():
        for epoch in epochs:
            path=weight_root/f'epoch{epoch}/weights.pt';saved=torch.load(path,map_location='cuda',weights_only=False)
            parts['attention'].load_state_dict(saved['attention'],strict=True);parts['heads'].load_state_dict(saved['heads'],strict=True)
            weights.append(ref(path));scores=[];logits=[]
            for j,ii in enumerate(chunks):
                summaries=torch.tensor(all_values[[lookup[int(i)] for i in ii]],device='cuda')
                query=parts['position'](summaries.flatten(2))
                h=parts['attention'](query,torch.tensor(np.asarray(scene[ii]),device='cuda'))+torch.tensor(np.asarray(ego[ii]),device='cuda')
                raw=torch.stack([parts['heads'][key](h).squeeze(-1) for key in KEYS],-1)
                scores.append(proxy(raw).cpu().numpy());logits.append(raw.cpu().numpy())
                if j%16==0:save(target/'LIVE.json',dict(time=stamp(),epoch=epoch,completed=j+1,total=len(chunks)),replace=True)
            value=np.concatenate(scores) if scores else np.empty((0,33),np.float32)
            raw=np.concatenate(logits) if logits else np.empty((0,33,6),np.float32)
            assert value.shape==(len(selected),33) and raw.shape==(len(selected),33,6) and np.isfinite(value).all()
            values.append(dict(epoch=epoch,result=artifact(target/f'epoch{epoch}.npz',indices=selected,
                scores=value,component_logits=raw,choice=value.argmax(1)),weights=weights[-1]))
    torch.cuda.synchronize()
    save(target/'COMPLETE.json',dict(status='COMPLETE_B21_F_CHOICES_RANK',time=stamp(),rank=a.rank,world=a.world,
        scenes=len(selected),epochs=epochs,rows=values,CPU_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-start,
        peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
        original_G_calls=0,all_candidates_scored_jointly=True,engineering_only=a.engineering))


def pool(a):
    import numpy as np
    from b21_pair_worker_v2 import artifact
    cfg=read(a.config);epochs=epochs_for(cfg,a);root=destination(cfg,a)
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==(1 if a.dsw else 16)
    logs=root/'launch';logs.mkdir(parents=True,exist_ok=False);children=[];start=time.perf_counter()
    for rank,device in enumerate(devices):
        log=(logs/f'rank{rank:02d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--config',a.config,'--population',a.population,
            '--rank',str(rank),'--world',str(len(devices)),'--limit',str(a.limit),'--tag',a.tag,'--epochs',a.epochs]
        if a.scene_prefix:cmd+=['--scene-prefix',a.scene_prefix]
        if a.prediction:cmd+=['--prediction',a.prediction]
        if a.weights_root:cmd+=['--weights-root',a.weights_root]
        if a.engineering:cmd+=['--engineering']
        children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT),log,rank))
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,returncode=rc))
    assert not errors,errors
    receipts=[read(root/f'workers/rank{rank:02d}/COMPLETE.json') for rank in range(len(devices))];rows=[]
    expected=np.asarray(read(NV/'resources/DATA.json')['indices'][a.population],np.int64)
    if a.limit:expected=expected[:a.limit]
    for epoch in epochs:
        sources=[next(r for r in receipt['rows'] if r['epoch']==epoch) for receipt in receipts]
        assert len({r['weights']['sha256'] for r in sources})==1
        packs=[np.load(r['result']['path']) for r in sources]
        indices=np.concatenate([p['indices'] for p in packs]);order=np.argsort(indices)
        assert np.array_equal(indices[order],np.sort(expected))
        arrays={key:np.concatenate([p[key] for p in packs])[order] for key in ['scores','component_logits','choice']}
        rows.append(dict(epoch=epoch,result=artifact(root/f'epoch{epoch}.npz',indices=indices[order],**arrays),weights=sources[0]['weights']))
    save(root/'COMPLETE.json',dict(status='PASS_B21_ALL_REQUIRED_F_CHOICES',time=stamp(),population=a.population,scenes=len(expected),
        rows=rows,original_G_calls=0,choice_uses_only_S0_summaries=True,choice_fixed_S0_S4=True,
        all_33_candidates_jointly_scored=True,engineering_only=a.engineering,
        cost=dict(wall_seconds=time.perf_counter()-start,allocated_GPU_hours=len(devices)*(time.perf_counter()-start)/3600,
            CPU_seconds=sum(r['CPU_seconds'] for r in receipts),devices=len(devices),stages_not_training=True)))
    print('B21_F_CHOICES_READY',cfg['name'],a.population,epochs,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool']);p.add_argument('--config',required=True)
    p.add_argument('--population',choices=['TRAIN','TUNE','TEST'],default='TUNE');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--tag',default='DSW');p.add_argument('--epochs',default='0,1,2,3,4')
    p.add_argument('--scene-prefix',default='');p.add_argument('--prediction',default='');p.add_argument('--weights-root',default='');p.add_argument('--engineering',action='store_true');p.add_argument('--dsw',action='store_true')
    a=p.parse_args();(worker if a.action=='worker' else pool)(a)
