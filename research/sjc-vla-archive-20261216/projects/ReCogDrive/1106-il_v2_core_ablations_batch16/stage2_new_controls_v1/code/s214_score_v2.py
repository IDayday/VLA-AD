"""Zero-adaptation official Nav2 scoring of each random bank's actual S0 plans."""
from s215_common_v1 import *
import argparse,concurrent.futures,subprocess

def locate(path):
    lib=read(path);assert lib['kind']=='S213_FULL_RANDOM384_RANDOM_MAGNITUDE'
    folder=ROOT/'S214_native_random_recovery_v2'/f"C{lib['construction_seed']}"
    feedback=B16/'feedback'/lib['branch']/lib['variant']/f"K{lib['K']}"
    return lib,folder,feedback

def worker(a):
    setup('s214/'+str(read(a.library)['construction_seed'])+'/'+a.scope+'/'+str(a.rank),'native')
    import numpy as np,torch
    sys.path.insert(0,str(B16/'code'));import native_nav2_common_v1 as native
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    lib,folder,fbroot=locate(a.library);context=read(ROOT/'S214_native_random/context/COMPLETE.json')
    parts,visual,embeds,size,checkpoint=native.load_native()
    assert checkpoint['weights']==context['weights']
    parts.cuda().eval().requires_grad_(False)
    scenes=np.load(context['scene'],mmap_mode='r');egos=np.load(context['ego'],mmap_mode='r')
    source=inputs();checks=[]
    if a.scope=='DSW':
        cases=list((fbroot/'DSW/cases').glob('*/COMPLETE.json'));assert len(cases)==1
        receipt=read(cases[0]);ids=np.array([receipt['index']]);plans=np.load(receipt['arrays']['path'])['trajectories'][0,:,0][None]
        visual.cuda().eval().requires_grad_(False);embeds=embeds.detach().cuda()
    else:
        fb=read(fbroot/'merged/v1/L0/COMPLETE.json');plans=np.load(fb['arrays']['trajectories'],mmap_mode='r')
        assert plans.shape==(115434,33,5,8,3)
        ids=np.arange(115434) if a.scope=='formal' else np.asarray(read(read(B16/'resources/PHYSICAL_INPUTS.json')['cases']['path'])['teacher32'][:128])
        ids=ids[a.rank::a.world];del visual,embeds
    target=folder/a.scope/f'rank{a.rank:02d}';target.mkdir(parents=True,exist_ok=False)
    scores=[];logits=[];begin=time.monotonic()
    with torch.inference_mode():
        for start in range(0,len(ids),32):
            ix=ids[start:start+32]
            p=plans if a.scope=='DSW' else np.array(plans[ix,:,0])
            # Cached ego is already encoded; do not apply hist_encoding twice.
            memory=torch.from_numpy(np.array(scenes[ix])).cuda();ego=torch.from_numpy(np.array(egos[ix])).cuda()
            query=parts['position'](torch.from_numpy(p).cuda().flatten(-2))
            hidden=parts['attention'](query,memory)+ego[:,None]
            l=torch.stack([parts['heads'][k](hidden).squeeze(-1) for k in native.KEYS],-1);q=native.official_proxy(l)
            assert l.shape==(len(ix),33,6) and torch.isfinite(l).all()
            assert not torch.isnan(q).any() and torch.isfinite(q).any(1).all()
            if a.scope=='DSW':
                image,raw_ego=material(source['rows'][int(ix[0])],size)
                raw_scene=visual(torch.from_numpy(image)[None].cuda(),embeds)
                raw_value,_=native.score(parts,raw_scene,torch.from_numpy(raw_ego)[None].cuda(),torch.from_numpy(p).cuda())
                error=float(abs(raw_value-q).max());assert error<.002
                assert int(raw_value.argmax())==int(q.argmax())
                checks.append(dict(index=int(ix[0]),raw_visual_cache_score_error=error,choice_exact=True,
                    joint_candidates=33,actual_S0_trajectories=True))
            scores.append(q.cpu().numpy());logits.append(l.cpu().numpy())
            done=start+len(ix);progress(done,len(ids),'S214_native_Nav2_'+a.scope)
            tmp=target/'LIVE.tmp';tmp.write_text(json.dumps(dict(done=done,total=len(ids),seconds=time.monotonic()-begin)));tmp.replace(target/'LIVE.json')
    file=target/'RESULTS.npz';np.savez(file,indices=ids,scores=np.concatenate(scores),logits=np.concatenate(logits))
    save(target/'COMPLETE.json',dict(status='COMPLETE_S214_NATIVE_SCORE_RANK',arrays=ref(file),scenes=len(ids),
        scope=a.scope,rank=a.rank,checks=checks,context=ref(ROOT/'S214_native_random/context/COMPLETE.json'),
        library=ref(a.library),weights=checkpoint['weights'],joint_candidates=33,zero_adaptation=True))
    print('S214_NATIVE_SCORE_RANK_DONE',lib['construction_seed'],a.scope,a.rank,len(ids),flush=True)

def merge(a):
    setup('s214_merge/'+str(read(a.library)['construction_seed'])+'/'+a.scope,'metric')
    import numpy as np
    lib,folder,fbroot=locate(a.library)
    arrays=[np.load(read(folder/a.scope/f'rank{r:02d}/COMPLETE.json')['arrays']['path']) for r in range(16)]
    ids=np.concatenate([z['indices'] for z in arrays]);order=ids.argsort();ids=ids[order]
    scores=np.concatenate([z['scores'] for z in arrays])[order];logits=np.concatenate([z['logits'] for z in arrays])[order]
    if a.scope=='real16':
        dsw=np.load(read(folder/'DSW/rank00/COMPLETE.json')['arrays']['path'])
        where=[int(np.flatnonzero(ids==i)[0]) for i in dsw['indices']]
        error=float(abs(dsw['scores']-scores[where]).max());assert error<.002
        assert np.array_equal(dsw['scores'].argmax(1),scores[where].argmax(1))
        save(folder/'REAL16_ACCEPTANCE_V1.json',dict(status='PASS_S214_NATIVE_ACTUAL16_DSW_MATCH',
            scenes=len(ids),maximum_proxy_error=error,choices_exact=True,devices=16));return
    assert a.scope=='formal' and np.array_equal(ids,np.arange(115434))
    sys.path.insert(0,str(B16/'frozen/train_v1'));from b13_v2_policy_math import compose
    fb=read(fbroot/'merged/v1/L0/COMPLETE.json');terms=np.load(fb['arrays']['terms'],mmap_mode='r')
    edge=np.load(fb['arrays']['edge'],mmap_mode='r');prev=np.load(fb['previous']);rows=[];data=inputs()
    for pop in ['TRAIN','TUNE','TEST']:
        ix=np.array(data['indices'][pop]);lookup={int(i):j for j,i in enumerate(ix)}
        previous=np.array([lookup.get(int(prev[i]),-1) for i in ix]);choice=scores[ix].argmax(1)
        value=compose(np.array(terms[ix]),np.array(edge[ix]),previous,choice)
        base=compose(np.array(terms[ix]),np.array(edge[ix]),previous,np.zeros(len(ix),int))
        out=folder/'formal'/pop;out.mkdir(parents=True,exist_ok=True);p=out/'RESULTS.npz'
        np.savez(p,indices=ix,scores=scores[ix],component_logits=logits[ix],choice=choice,selected_per_noise=value,Base_per_noise=base)
        oracle=next(r for r in fb['rows'] if r['population']==pop)
        rows.append(dict(population=pop,scenes=len(ix),ePDMS=float(value.mean()),Base_ePDMS=float(base.mean()),
            delta=float((value-base).mean()),result=ref(p),Oracle=oracle))
    save(folder/'formal/COMPLETE.json',dict(status='COMPLETE_S214_NATIVE_RANDOM_FIXED_S0_POLICY',rows=rows,
        library=ref(a.library),feedback=ref(fbroot/'merged/v1/L0/COMPLETE.json'),
        native_four_views=True,no_training_or_calibration=True,S0_choice_applies_all_five_noises=True,
        not_native_DrivoR_64_generator=True))
    print('S214_FULL_ORDINARY_POLICY_DONE',lib['construction_seed'],[(r['population'],r['ePDMS']) for r in rows],flush=True)

def child_environment(device):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)
    env.pop('COMPUTE_POOL_RUN_DIR',None)
    return env

def launch(a):
    lib,folder,_=locate(a.library);devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    logs=folder/a.scope/'launch';logs.mkdir(parents=True,exist_ok=False);jobs=[]
    try:
        for rank,device in enumerate(devices):
            f=(logs/f'rank{rank:02d}.log').open('x')
            p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--library',a.library,
                '--scope',a.scope,'--rank',str(rank),'--world','16'],env=child_environment(device),stdout=f,stderr=subprocess.STDOUT)
            jobs.append((p,f))
        while any(p.poll() is None for p,_ in jobs):
            assert all(p.poll() in [None,0] for p,_ in jobs)
            progress(sum(read(p)['done'] for p in (folder/a.scope).glob('rank*/LIVE.json')),115434 if a.scope=='formal' else 128,'S214_native16_'+a.scope)
            time.sleep(10)
        assert all(p.returncode==0 for p,_ in jobs)
        progress(115434 if a.scope=='formal' else 128,115434 if a.scope=='formal' else 128,'S214_native16_'+a.scope)
        merge(a)
    finally:
        for p,_ in jobs:
            if p.poll() is None:p.terminate()
        for p,f in jobs:p.wait();f.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','launch']);p.add_argument('--library',required=True)
    p.add_argument('--scope',choices=['DSW','real16','formal'],default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1)
    a=p.parse_args();globals()[a.action](a)
