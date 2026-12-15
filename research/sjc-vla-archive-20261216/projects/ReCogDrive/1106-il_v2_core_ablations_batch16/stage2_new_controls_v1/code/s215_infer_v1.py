"""Full raw-image native Nav2 64-proposal forward; deterministic, zero adaptation."""
from s215_common_v1 import *
import argparse,concurrent.futures,subprocess

def worker(a):
    setup('infer/'+a.scope+'/'+str(a.rank),'native')
    import numpy as np,torch
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    model,cfg,audit=load_native();versions=[(p,p._version) for p in model.parameters()]
    source=inputs();ids=np.array(source['indices']['TEST'],np.int64)
    if a.scope=='DSW':ids=ids[:2]
    elif a.scope=='real16':ids=ids[:128]
    ids=ids[a.rank::a.world]
    folder=OUT/'generation'/a.scope/f'rank{a.rank:02d}';folder.mkdir(parents=True,exist_ok=False)
    proposals=[];scores=[];logits=[];checks=[];start=time.monotonic()
    keys=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','driving_direction_compliance','comfort']
    with concurrent.futures.ThreadPoolExecutor(2) as cpu,torch.inference_mode():
        future=cpu.submit(material,source['rows'][int(ids[0])],tuple(cfg.image_size)) if len(ids) else None
        for j,index in enumerate(ids):
            image,ego=future.result()
            if j+1<len(ids):future=cpu.submit(material,source['rows'][int(ids[j+1])],tuple(cfg.image_size))
            features=dict(image=torch.from_numpy(image)[None].pin_memory().cuda(non_blocking=True),
                          ego_status=torch.from_numpy(ego)[None,None].cuda())
            native=model(features);p=native['proposals'];q=native['pdm_score'];l=torch.stack([native['pred_logit'][k] for k in keys],-1)
            if l.ndim==4:l=l.squeeze(-2)
            assert p.shape==(1,64,8,3) and q.shape==(1,64) and l.shape==(1,64,6),(p.shape,q.shape,l.shape)
            assert torch.isfinite(p).all() and torch.isfinite(l).all() and not torch.isnan(q).any()
            if a.scope=='DSW':
                again=model(features)
                assert torch.equal(p,again['proposals']) and torch.equal(q,again['pdm_score'])
                sys.path.append(str(W/'1028-drivor_batch1/code'))
                from dr_model import fresh_features
                original={k:v[None].cuda() for k,v in fresh_features(int(index),cfg).items()}
                assert original['image'].shape==features['image'].shape
                image_error=float(abs(original['image']-features['image']).max())
                ego_error=float(abs(original['ego_status'][:,-1]-features['ego_status'][:,-1]).max())
                assert image_error==0 and ego_error<1e-6
                original_result=model(original)
                pe=float(abs(original_result['proposals']-p).max());qe=float(abs(original_result['pdm_score']-q).max())
                assert pe<2e-4 and qe<.001
                assert int(original_result['pdm_score'].argmax())==int(q.argmax())
                checks.append(dict(index=int(index),official_feature_builder_image_error=image_error,
                    official_feature_builder_ego_error=ego_error,proposals_error=pe,proxy_error=qe,
                    selected_candidate_exact=True,repeat_deterministic=True))
            proposals.append(p[0].cpu().numpy());scores.append(q[0].cpu().numpy());logits.append(l[0].cpu().numpy())
            if (j+1)%32==0 or j+1==len(ids):
                live=folder/'LIVE.json';tmp=live.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),done=j+1,total=len(ids),seconds=time.monotonic()-start)))
                tmp.replace(live)
    assert all(p._version==v and p.grad is None for p,v in versions)
    pp=np.asarray(proposals,np.float32);qq=np.asarray(scores,np.float32);ll=np.asarray(logits,np.float32)
    selected=qq.argmax(1);chosen=pp[np.arange(len(pp)),selected]
    path=folder/'RESULTS.npz';np.savez(path,indices=ids,proposals=pp,proxy=qq,logits=ll,choice=selected,selected=chosen)
    save(folder/'COMPLETE.json',dict(status='COMPLETE_S215_RAW_NATIVE64_INFERENCE_RANK',scenes=len(ids),rank=a.rank,
        world=a.world,audit=audit,arrays=ref(path),checks=checks,weights_unchanged=True,
        raw_images_reencoded=True,no_cached_visual_or_ReCogDrive_candidates=True,seconds=time.monotonic()-start))
    print('S215_NATIVE_RANK_COMPLETE',a.scope,a.rank,len(ids),flush=True)

def merge(scope,world):
    import numpy as np
    records=[read(OUT/f'generation/{scope}/rank{rank:02d}/COMPLETE.json') for rank in range(world)]
    arrays=[]
    for d in records:
        assert d['weights_unchanged'] and ref(d['arrays']['path'])==d['arrays']
        arrays.append(np.load(d['arrays']['path']))
    ids=np.concatenate([z['indices'] for z in arrays]);order=ids.argsort();ids=ids[order]
    expected=np.array(inputs()['indices']['TEST'],np.int64)
    if scope=='DSW':expected=expected[:2]
    elif scope=='real16':expected=expected[:128]
    assert np.array_equal(ids,np.sort(expected)) and len(set(ids.tolist()))==len(ids)
    values={k:np.concatenate([z[k] for z in arrays])[order] for k in ['proposals','proxy','logits','choice','selected']}
    assert values['proposals'].shape==(len(ids),64,8,3)
    assert np.array_equal(values['choice'],values['proxy'].argmax(1))
    if scope=='real16':
        dsw=np.load(read(OUT/'generation/DSW/rank00/COMPLETE.json')['arrays']['path'])
        loc={int(i):j for j,i in enumerate(ids)};positions=[loc[int(i)] for i in dsw['indices']]
        pe=float(abs(values['proposals'][positions]-dsw['proposals']).max())
        qe=float(abs(values['proxy'][positions]-dsw['proxy']).max())
        assert pe<2e-4 and qe<.001 and np.array_equal(values['choice'][positions],dsw['choice'])
        save(OUT/'REAL16_ACCEPTANCE_V1.json',dict(status='PASS_S215_ACTUAL_NATIVE64_ALL16_MATCH_DSW',scenes=len(ids),
            devices=16,maximum_proposals_error=pe,maximum_proxy_error=qe,DSW_choices_exact=True))
    elif scope=='formal':
        folder=OUT/'generation/formal';p=folder/'TEST_NATIVE64.npz';np.savez(p,indices=ids,**values)
        save(folder/'COMPLETE.json',dict(status='COMPLETE_S215_ALL12146_NATIVE64_TEST',scenes=len(ids),arrays=ref(p),
             workers=[ref(OUT/f'generation/{scope}/rank{i:02d}/COMPLETE.json') for i in range(world)],
             deterministic_not_five_diffusion_samples=True,native_four_views=True,zero_adaptation=True))
    print('S215_GENERATION_MERGED',scope,len(ids),flush=True)

def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=OUT/'generation'/a.scope/'launch';folder.mkdir(parents=True,exist_ok=False);jobs=[]
    try:
        for rank,device in enumerate(devices):
            log=(folder/f'rank{rank:02d}.log').open('x')
            p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world','16'],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT)
            jobs.append((p,log))
        while any(p.poll() is None for p,_ in jobs):
            assert all(p.poll() in [None,0] for p,_ in jobs),'Native DrivoR rank failed'
            done=sum(read(p)['done'] for p in (OUT/'generation'/a.scope).glob('rank*/LIVE.json'))
            progress(done,128 if a.scope=='real16' else 12146,'S215_native64_'+a.scope);time.sleep(10)
        assert all(p.returncode==0 for p,_ in jobs);merge(a.scope,16)
    finally:
        for p,_ in jobs:
            if p.poll() is None:p.terminate()
        for p,log in jobs:p.wait();log.close()

def smoke(a):
    import fcntl
    p=B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
    with p.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);worker(a)
        save(OUT/'DSW_ACCEPTANCE_V1.json',dict(status='PASS_S215_RAW_FULL_MODEL_DSW',
            source=ref(OUT/'generation/DSW/rank00/COMPLETE.json'),single_DSW_GPU=True,
            actual_native_64_generator_and_joint_scorer=True,not_a_formal_multicard_acceptance=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','launch','smoke']);p.add_argument('--scope',choices=['DSW','real16','formal'],default='DSW')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);a=p.parse_args();globals()[a.action](a)
