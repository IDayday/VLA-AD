"""Updated native policy, five fixed noises, full-population actual-policy v2 EC."""
from cpt_common_v1 import *
from cpt_io_v1 import atomic_npy
import argparse,subprocess,concurrent.futures,multiprocessing,pickle,lzma

def location(a):return ROOT/('evaluation' if a.scope=='formal' else 'engineering/evaluation/'+a.scope)/a.experiment/f'U{a.update:08d}'/a.population

def generate(a):
    setup(f'eval/{a.experiment}/{a.update}/{a.population}/{a.rank}')
    import torch,numpy as np
    from cpt_model_v1 import Model,Reader
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=ROOT/'runs'/a.experiment/(a.training_scope or 'formal')/f'U{a.update:08d}_COMPLETE.json'
    proof=read(source)
    if a.update==0:
        assert proof['status']=='FROZEN_CPT_NATIVE_MODE_E0'
        saved=dict(config=read(ROOT/'configs'/(a.experiment+'.json')))
        model=Model(saved['config'],deployment=True)
    else:
        saved=torch.load(proof['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
        model=Model(saved['config'],deployment=True);model.restore_actor(saved['actor'])
    model.eval().requires_grad_(False)
    reader=Reader();data=read(NV/'resources/DATA.json');ids=data['indices'][a.population]
    if a.case_limit:ids=ids[:a.case_limit]
    ids=ids[a.rank::a.world]
    if a.limit:ids=ids[:a.limit]
    begin=time.monotonic()
    for number,i in enumerate(ids):
        row=dict(data['rows'][i],domain='REAL',identity='REAL|'+data['rows'][i]['token'])
        folder=location(a)/'generation/cases'/row['token'];receipt=folder/'COMPLETE.json'
        if receipt.exists():assert read(receipt)['model_source']==ref(source);continue
        item=reader.one(row,language=saved['config']['kind']=='SFT',need_base=saved['config']['kind']!='SFT')
        with torch.no_grad():
            hidden=model.hidden(item);aux=item['aux'][None].cuda()
            plans=np.asarray([model.trajectory(hidden,aux,row['token'],n).float().cpu().numpy() for n in range(5)],np.float32)
        assert plans.shape==(5,8,3) and np.isfinite(plans).all()
        artifact=atomic_npy(folder/'PLANS.npy',plans)
        save(receipt,dict(status='COMPLETE_NATIVE_FIVE_NOISE_PLANS',index=i,token=row['token'],model_source=ref(source),array=artifact,noises=list(range(5)),ordinary_native5steps=True,VLM_updated=saved['config']['kind']=='SFT'))
        if number%10==0:save(location(a)/'generation/workers'/f'rank{a.rank:03d}_LIVE_V4.json',dict(completed=number+1,total=len(ids)),replace=True)
    save(location(a)/'generation/workers'/f'rank{a.rank:03d}_V4.json',dict(status='COMPLETE_NATIVE_PLAN_RANK',scenes=len(ids),world=a.world,seconds=time.monotonic()-begin))

def gpu_pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;workers=32;children=[];folder=location(a)/'generation/launch_v4';folder.mkdir(parents=True,exist_ok=True)
    for rank,device in enumerate(devices*2):
        log=(folder/f'rank{rank:03d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'generate','--experiment',a.experiment,'--update',str(a.update),'--population',a.population,'--rank',str(rank),'--world',str(workers),'--scope',a.scope,'--limit',str(a.limit),'--training-scope',a.training_scope,'--case-limit',str(a.case_limit)]
        children.append((subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)),log,rank))
    errors=[];last=-1
    while any(c.poll() is None for c,_,_ in children):
        completed=0
        for _,_,rank in children:
            done=location(a)/'generation/workers'/f'rank{rank:03d}_V4.json'
            live=location(a)/'generation/workers'/f'rank{rank:03d}_LIVE_V4.json'
            if done.exists():completed+=read(done)['scenes']
            elif live.exists():completed+=read(live)['completed']
        total=a.case_limit or len(read(NV/'resources/DATA.json')['indices'][a.population])
        if completed>last:progress(completed,total,'native_plans_'+a.experiment+'_'+a.population);last=completed
        time.sleep(10)
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,returncode=rc))
    assert not errors,errors
    save(location(a)/'generation/COMPLETE.json',dict(status='COMPLETE_NATIVE_FULL_POPULATION_PLANS',population=a.population,world=32,actual_gpus=16,
      scenes=sum(read(location(a)/'generation/workers'/f'rank{j:03d}_V4.json')['scenes'] for j in range(workers)),five_noises=True,engineering_only=a.scope!='formal'))

def metric_init():
    setup('evaluation_metric/'+str(os.getpid()),'v2')
    from nv2_common import scoring,sampling
    global SIM,SCORER,TRAFFIC,SAMPLING
    SIM,SCORER,TRAFFIC=scoring();SAMPLING=sampling()

def score_one(job):
    base_path,pop,row=job;import numpy as np
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    base=Path(base_path);folder=base/'metric/cases'/row['token'];receipt=folder/'COMPLETE.json'
    if receipt.exists():return read(receipt)
    source=base/'generation/cases'/row['token']/'COMPLETE.json';pred=read(source);plans=np.load(pred['array']['path'])
    cachefile=read(NV/f'results/{pop}/case{row["global_index"]:06d}/COMPLETE.json')['cache']
    with lzma.open(cachefile,'rb') as f:cache=pickle.load(f)
    records=[]
    for noise,plan in enumerate(plans):
        value,states=pdm_score(cache,Trajectory(plan),SAMPLING,SIM,SCORER,TRAFFIC);d=value.iloc[0].to_dict()
        assert np.isfinite(states).all() and np.isfinite(d['pdm_score'])
        d.update(token=row['token'],index=row['global_index'],noise=noise,log_name=cache.log_name,frame_type=cache.scene_type,start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states);records.append(d)
    folder.mkdir(parents=True,exist_ok=True);path=folder/'RAW.pkl';assert not path.exists();temp=path.with_suffix('.tmp');temp.write_bytes(pickle.dumps(records,protocol=pickle.HIGHEST_PROTOCOL));os.link(temp,path);temp.unlink()
    d=dict(status='COMPLETE_UPDATED_NATIVE_POLICY_V2_RAW',index=row['global_index'],token=row['token'],records=5,raw=ref(path),prediction=ref(source));save(receipt,d);return d

def metric(a):
    setup('metric_parent/'+a.experiment+'/'+a.population,'v2');data=read(NV/'resources/DATA.json');ids=data['indices'][a.population]
    if a.case_limit:ids=ids[:a.case_limit]
    jobs=[(str(location(a)),a.population,data['rows'][i]) for i in ids]
    assert read(location(a)/'generation/COMPLETE.json')['scenes']==len(ids)
    with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=metric_init) as pool:
        futures=iter(jobs);pending={pool.submit(score_one,next(futures)) for _ in range(min(2*a.workers,len(jobs)))};count=0
        while pending:
            done,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                f.result();count+=1;job=next(futures,None)
                if job is not None:pending.add(pool.submit(score_one,job))
            progress(count,len(jobs),'native_official_v2_'+a.experiment+'_'+a.population)
    save(location(a)/'metric/COMPLETE.json',dict(status='COMPLETE_UPDATED_NATIVE_POLICY_FULL_V2_RAW',scenes=count,population=a.population))

def merge(a):
    setup('merge/'+a.experiment+'/'+a.population,'v2');import numpy as np,pandas as pd
    from nv2_common import sampling
    from nv2_fast_ec import aggregate
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
    from nv2_accept import formula
    data=read(NV/'resources/DATA.json');ids=data['indices'][a.population]
    if a.case_limit:ids=ids[:a.case_limit]
    records=[]
    for i in ids:
        row=data['rows'][i];proof=read(location(a)/'metric/cases'/row['token']/'COMPLETE.json');assert proof['index']==i and ref(proof['raw']['path'])==proof['raw']
        records+=pickle.loads(Path(proof['raw']['path']).read_bytes())
    frame=pd.DataFrame(records);assert len(frame)==len(ids)*5;noises=[];values=[];sources=[]
    for noise in range(5):
        raw=frame[frame.noise==noise].copy();assert len(raw)==len(ids) and raw.token.nunique()==len(ids)
        final=compute_final_scores(aggregate(infer_start_adjacent_mapping(raw),raw,sampling())).sort_values('index');assert np.array_equal(final['index'],sorted(ids))
        assert np.isfinite(final.score).all() and abs(formula(final)-final.score).max()<1e-12
        path=location(a)/f'S{noise}.csv';assert not path.exists();final.to_csv(path,index=False);sources.append(ref(path));values.append(final.score.to_numpy()*100);noises.append(float(final.score.mean()*100))
    artifact=atomic_npy(location(a)/'SCORES.npy',np.asarray(values).T)
    save(location(a)/'COMPLETE.json',dict(status='PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION',experiment=a.experiment,update=a.update,population=a.population,scenes=len(ids),
      ePDMS=float(np.mean(noises)),per_noise=noises,result=artifact,CSVs=sources,exact_actual_policy_joint_EC=True,engineering_only=a.scope!='formal',full_population=not bool(a.case_limit),
      source_model=ref(ROOT/'runs'/a.experiment/(a.training_scope or 'formal')/f'U{a.update:08d}_COMPLETE.json'),TEST_not_used_for_checkpoint_or_extension_selection=True))
    print('NATIVE_FULL_OFFICIAL_EVALUATION_PASS',a.experiment,a.update,a.population,np.mean(noises),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['generate','gpu_pool','metric','merge']);p.add_argument('--experiment',required=True);p.add_argument('--update',type=int,default=0);p.add_argument('--population',choices=['TRAIN','TUNE','TEST'],default='TUNE');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--workers',type=int,default=112);p.add_argument('--scope',default='formal');p.add_argument('--limit',type=int,default=0);p.add_argument('--training-scope',default='');p.add_argument('--case-limit',type=int,default=0);a=p.parse_args();globals()[a.mode](a)
