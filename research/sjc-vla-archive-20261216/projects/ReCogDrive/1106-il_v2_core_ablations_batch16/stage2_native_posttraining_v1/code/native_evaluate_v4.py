"""Updated native policy, five fixed noises, full-population actual-policy v2 EC."""
from native_common_v1 import *
import argparse,subprocess,concurrent.futures,multiprocessing,pickle,lzma

def location(a):return ROOT/('evaluation' if a.scope=='formal' else 'engineering/evaluation/'+a.scope)/a.experiment/f'segment{a.segment:02d}'/a.population

def generate(a):
    setup(f'eval/{a.experiment}/{a.segment}/{a.population}/{a.rank}');import torch,numpy as np
    from native_model_v1 import head,Reader
    from transformers.feature_extraction_utils import BatchFeature
    from b13_common import seed
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=ROOT/'runs'/a.experiment/(a.training_scope or read(ROOT/'resources/ACTIVE_TRAINING_SCOPES_V1.json')[a.experiment])/f'segment{a.segment:02d}/COMPLETE.json';proof=read(source);saved=torch.load(proof['weights']['path'],map_location='cpu',weights_only=False)
    model=head();model.load_state_dict(saved['actor'],strict=True);model.eval().requires_grad_(False);reader=Reader();data=read(NV/'resources/DATA.json');ids=data['indices'][a.population];ids=ids[:a.case_limit] if a.case_limit else ids;ids=ids[a.rank::a.world];ids=ids[:a.limit] if a.limit else ids
    begin=time.monotonic()
    for number,i in enumerate(ids):
        row=dict(data['rows'][i],domain='REAL',identity='REAL|'+data['rows'][i]['token']);folder=location(a)/'generation/cases'/row['token'];receipt=folder/'COMPLETE.json'
        if receipt.exists():assert read(receipt)['model_source']==ref(source);continue
        h,aux,gt=reader.batch([row]);h=h.cuda();aux=aux.cuda();plans=[]
        with torch.no_grad():
            for noise in range(5):
                torch.manual_seed(seed(row['token'],noise));torch.cuda.manual_seed_all(seed(row['token'],noise))
                pred=model.get_action(h,BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20])),deterministic=False)['pred_traj']
                plans.append(pred[0].float().cpu().numpy())
        plans=np.asarray(plans,np.float32);assert plans.shape==(5,8,3) and np.isfinite(plans).all()
        artifact=atomic_npy(folder/'PLANS.npy',plans);save(receipt,dict(status='COMPLETE_NATIVE_FIVE_NOISE_PLANS',index=i,token=row['token'],model_source=ref(source),array=artifact,noises=list(range(5)),ordinary_native5steps=True))
        if number%10==0:save(location(a)/'generation/workers'/f'rank{a.rank:03d}_LIVE_V4.json',dict(completed=number+1,total=len(ids)),replace=True)
    save(location(a)/'generation/workers'/f'rank{a.rank:03d}_V4.json',dict(status='COMPLETE_NATIVE_PLAN_RANK',scenes=len(ids),world=a.world,seconds=time.monotonic()-begin))

def gpu_pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;workers=64;children=[];folder=location(a)/'generation/launch_v4';folder.mkdir(parents=True,exist_ok=True)
    for rank,device in enumerate(devices*4):
        log=(folder/f'rank{rank:03d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'generate','--experiment',a.experiment,'--segment',str(a.segment),'--population',a.population,'--rank',str(rank),'--world',str(workers),'--scope',a.scope,'--limit',str(a.limit),'--training-scope',a.training_scope,'--case-limit',str(a.case_limit)]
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
    save(location(a)/'generation/COMPLETE.json',dict(status='COMPLETE_NATIVE_FULL_POPULATION_PLANS',population=a.population,world=64,actual_gpus=16,
      scenes=sum(read(location(a)/'generation/workers'/f'rank{j:03d}_V4.json')['scenes'] for j in range(workers)),five_noises=True,engineering_only=a.scope!='formal'))

def metric_init():
    setup('evaluation_metric/'+str(os.getpid()),'v2')
    from nv2_common import scoring,sampling
    global SIM,SCORER,TRAFFIC,SAMPLING
    SIM,SCORER,TRAFFIC=scoring();SAMPLING=sampling()

def score_one(job):
    experiment,segment,pop,row=job;import numpy as np
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    base=ROOT/'evaluation'/experiment/f'segment{segment:02d}'/pop;folder=base/'metric/cases'/row['token'];receipt=folder/'COMPLETE.json'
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
    setup('metric_parent/'+a.experiment+'/'+a.population,'v2');data=read(NV/'resources/DATA.json');ids=data['indices'][a.population];jobs=[(a.experiment,a.segment,a.population,data['rows'][i]) for i in ids]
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
    data=read(NV/'resources/DATA.json');ids=data['indices'][a.population];records=[]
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
    save(location(a)/'COMPLETE.json',dict(status='PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION',experiment=a.experiment,segment=a.segment,population=a.population,scenes=len(ids),
      ePDMS=float(np.mean(noises)),per_noise=noises,result=artifact,CSVs=sources,exact_actual_policy_joint_EC=True,
      source_model=ref(ROOT/'runs'/a.experiment/(a.training_scope or read(ROOT/'resources/ACTIVE_TRAINING_SCOPES_V1.json')[a.experiment])/f'segment{a.segment:02d}/COMPLETE.json'),test_not_for_training_selection=a.population!='TEST'))
    print('NATIVE_FULL_OFFICIAL_EVALUATION_PASS',a.experiment,a.segment,a.population,np.mean(noises),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['generate','gpu_pool','metric','merge']);p.add_argument('--experiment',required=True);p.add_argument('--segment',type=int,default=0);p.add_argument('--population',choices=['TRAIN','TUNE','TEST'],default='TUNE');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--workers',type=int,default=112);p.add_argument('--scope',default='formal');p.add_argument('--limit',type=int,default=0);p.add_argument('--training-scope',default='');p.add_argument('--case-limit',type=int,default=0);a=p.parse_args();globals()[a.mode](a)
