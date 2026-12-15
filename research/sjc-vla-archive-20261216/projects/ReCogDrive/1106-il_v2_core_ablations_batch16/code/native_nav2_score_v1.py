"""Official Nav2 scores the frozen actual S0 candidates, with no adaptation."""
from native_nav2_common_v1 import *
import argparse,numpy as np,subprocess,concurrent.futures

def worker(a):
    setup(a.scope+'/rank'+str(a.rank));import torch
    assert torch.cuda.device_count()==1;torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    parts,visual,embeds,size,checkpoint=load_native();parts.cuda().eval().requires_grad_(False);visual.cuda().eval().requires_grad_(False);embeds=embeds.detach().cuda();inputs=read(D/'INPUTS.json');cfg=read(read(R/'resources/NEW_BASELINE.json')['config']['path']);fb=read(cfg['feedback']);plans=np.load(fb['arrays']['trajectories'],mmap_mode='r')
    ids=np.concatenate([inputs['indices'][p]for p in ['TEST','TUNE','TRAIN']]) if a.scope=='formal' else np.concatenate([inputs['indices'][p][:16]for p in ['TRAIN','TUNE','TEST']]);ids=ids[a.rank::a.world];root=D/a.scope/f'rank{a.rank:02}';root.mkdir(parents=True,exist_ok=False);scores=[];logits=[];scenes=[];egos=[];view=read(D/'PROTOCOL.json')['view'];cpu=concurrent.futures.ThreadPoolExecutor(2)
    def material(i):
        row=inputs['rows'][int(i)];paths=row['images']if view=='four' else row['images'][:1];return normalized_images(paths,size),np.array(row['ego11'],np.float32)
    future=cpu.submit(material,ids[0])if len(ids)else None
    with torch.inference_mode():
        for j,i in enumerate(ids):
            images,ego=future.result()
            if j+1<len(ids):future=cpu.submit(material,ids[j+1])
            x=torch.from_numpy(images)[None].pin_memory().cuda(non_blocking=True);e=torch.from_numpy(ego)[None].cuda();mem=visual(x,embeds if view=='four' else embeds[:,:1]);p=torch.tensor(np.array(plans[int(i),:,0]),device='cuda')[None];value,component=score(parts,mem,e,p)
            assert torch.isfinite(value).all() and component.shape==(1,33,6)
            scores.append(value[0].cpu().numpy());logits.append(component[0].cpu().numpy());scenes.append(mem[0].cpu().numpy());egos.append(parts['ego'](e)[0].cpu().numpy())
            if (j+1)%128==0 or j+1==len(ids):atomic(root/'LIVE.json',dict(done=j+1,total=len(ids)))
    cpu.shutdown();p=root/'RESULTS.npz';np.savez(p,indices=ids,scores=np.asarray(scores),logits=np.asarray(logits),scene=np.asarray(scenes),ego=np.asarray(egos));atomic(root/'COMPLETE.json',dict(status='COMPLETE_OFFICIAL_NAV2_ACTUAL_CANDIDATE_SCORING_RANK',arrays=ref(p),scenes=len(ids),view=view,weights=checkpoint['weights'],native_weights_frozen=True,S0_only_for_choice=True),True)
    print('NATIVE_NAV2_RANK_COMPLETE',a.scope,a.rank,len(ids),flush=True)

def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;root=D/a.scope/'launch';root.mkdir(parents=True,exist_ok=False);jobs=[]
    try:
        for rank,dev in enumerate(devices):
            f=(root/f'rank{rank:02}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world','16'];jobs.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev),stdout=f,stderr=subprocess.STDOUT),f))
        while any(p.poll()is None for p,_ in jobs):
            assert all(p.poll()in [None,0]for p,_ in jobs)
            total=115434 if a.scope=='formal'else 48;done=sum(read(p)['done']for p in (D/a.scope).glob('rank*/LIVE.json'));progress(done,total,'official_Nav2_all_16_ranks_'+a.scope);time.sleep(15)
        assert all(p.returncode==0 for p,_ in jobs);merge(a)
    finally:
        for p,_ in jobs:
            if p.poll()is None:p.terminate()
        for p,f in jobs:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            f.close()

def merge(a):
    setup('merge_'+a.scope);sys.path.insert(0,str(R/'frozen/train_v1'));from b13_v2_policy_math import compose
    root=D/a.scope;parts=[np.load(read(root/f'rank{r:02}/COMPLETE.json')['arrays']['path'])for r in range(16)];ids=np.concatenate([p['indices']for p in parts]);scores=np.concatenate([p['scores']for p in parts]);logits=np.concatenate([p['logits']for p in parts]);order=ids.argsort();ids=ids[order];scores=scores[order];logits=logits[order]
    if a.scope!='formal':
        ds=np.load(read(D/'DSW/rank00/COMPLETE.json')['arrays']['path']);ix=ds['indices'].argsort();assert np.array_equal(ds['indices'][ix],ids);err=float(abs(ds['scores'][ix]-scores).max());assert err<.001 and np.array_equal(ds['scores'][ix].argmax(1),scores.argmax(1));atomic(D/'REAL16_ACCEPTANCE.json',dict(status='PASS_OFFICIAL_NAV2_REAL16_CHOICES_AND_SCORES',maximum_score_error=err,scenes=len(ids),DSW_choices_exact=True),True);return
    assert np.array_equal(ids,np.arange(115434));cfg=read(read(R/'resources/NEW_BASELINE.json')['config']['path']);fb=read(cfg['feedback']);terms=np.load(fb['arrays']['terms'],mmap_mode='r');edge=np.load(fb['arrays']['edge'],mmap_mode='r');prev=np.load(fb['previous']);inputs=read(D/'INPUTS.json');rows=[]
    for pop in ['TRAIN','TUNE','TEST']:
        ix=np.array(inputs['indices'][pop]);lookup={int(i):j for j,i in enumerate(ix)};previous=np.array([lookup.get(int(prev[i]),-1)for i in ix]);choice=scores[ix].argmax(1);v=compose(np.array(terms[ix]),np.array(edge[ix]),previous,choice);b=compose(np.array(terms[ix]),np.array(edge[ix]),previous,np.zeros(len(ix),int));p=root/pop/'RESULTS.npz';p.parent.mkdir(parents=True,exist_ok=True);np.savez(p,indices=ix,scores=scores[ix],component_logits=logits[ix],choice=choice,selected_per_noise=v,Base_per_noise=b);rows.append(dict(population=pop,scenes=len(ix),ePDMS=float(v.mean()),Base_ePDMS=float(b.mean()),delta=float((v-b).mean()),result=ref(p)))
    atomic(root/'COMPLETE.json',dict(status='COMPLETE_OFFICIAL_NAV2_ZERO_ADAPTATION_REAL_TRAJECTORY_REFERENCE',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,protocol=ref(D/'PROTOCOL.json'),native_checkpoint=ref(R/'resources/OFFICIAL_NAV2_CHECKPOINT_V1.json'),choice='one S0 joint 33-candidate score; same expert S0-S4',no_training_or_calibration=True,candidate_source=ref(cfg['feedback']),not_native_DrivoR_64_generator_system=True),True);print('OFFICIAL_NAV2_FORMAL_COMPLETE',[(r['population'],r['ePDMS'])for r in rows],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','launch']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);a=p.parse_args();globals()[a.action](a)
