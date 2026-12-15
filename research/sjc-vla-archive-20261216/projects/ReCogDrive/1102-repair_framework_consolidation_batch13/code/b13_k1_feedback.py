"""Native RL feedback, coalesced across offline K1 variants; no online union."""
from b13_common import *
from b13_k1_fit import BASE,Bank
import argparse,concurrent.futures,multiprocessing

FIELDS=['score','no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','comfort','driving_direction_compliance']


def source(scope):return 'INNER' if scope.endswith('CAL') or scope=='CAL' else 'ALLTRAIN'
def root(scope):return BASE/'feedback'/scope
def specs(stage):
    names=read(BASE/f'fit/{stage}/BANK.json')['operators']
    return [dict(operator=n,dose=1.5) for n in names] if stage=='INNER' else [dict(operator=n,dose=d) for n in names for d in [1.,1.5,2.]]


def worker(a):
    environment('K1_feedback/'+a.scope+'/'+str(a.rank));check_code()
    import numpy as np,torch
    from b13_il_library import Inputs
    from b10_driver_teacher import load_head,sample_chain
    from b13_feedback_batch_kernel import candidate_chains
    from b13_strength_collect import score,score_init
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    manifest=read(BASE/'CASES.json');stage=source(a.scope);menu=specs(stage);count=len(menu)+1
    ids=manifest['CAL_indices'] if stage=='INNER' else list(range(115434))
    if a.scope.startswith('DSW'):ids=ids[:1] if stage=='INNER' else manifest['teacher_indices'][:1]
    elif a.scope.startswith('real16'):ids=manifest['CAL_indices'][:64] if stage=='INNER' else read(ROOT/'stage2_strength/L15/CASES.json')['engineering_panel']
    ids=ids[a.rank::a.world];folder=root(a.scope)/f'workers/{a.rank:03d}'
    if (folder/'COMPLETE.json').exists():return
    bank=Bank(stage);head=load_head().requires_grad_(False)
    reader=Inputs(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json')
    b8=W/'1028-drivor_trajectory_selection_batch8'
    original_plans=np.load(b8/'cache/candidates/D_C8_original/TRAJECTORIES.npy',mmap_mode='r')
    original_scores=np.load(b8/'analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r')
    teacher=set(manifest['teacher_indices']);start=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring,concurrent.futures.ThreadPoolExecutor(1) as loader:
        for chunk,first in enumerate(range(0,len(ids),32)):
            destination=folder/f'chunks/{chunk:04d}'
            if (destination/'COMPLETE.json').exists():continue
            batch=ids[first:first+32];plans=np.zeros((len(batch),count,5,8,3),np.float32)
            values=np.zeros((len(batch),count,5,7),np.float64);delta=np.zeros((len(batch),count,384),np.float32)
            targets=np.zeros((len(batch),count,8,3),np.float32);pending=loader.submit(reader.one,batch[0]);jobs=[]
            for j,i in enumerate(batch):
                case=manifest['cases'][i];entry=pending.result()
                if j+1<len(batch):pending=loader.submit(reader.one,batch[j+1])
                delta[j]=bank.shifts(entry['z'][entry['mask']].mean(0),'CAL' if stage=='INNER' else 'full')
                z=torch.tensor(entry['z'],device='cuda')[None];mask=torch.tensor(entry['mask'],device='cuda');aux=torch.tensor(entry['aux'],device='cuda')[None]
                plans[j,0]=original_plans[i,0];values[j,0]=original_scores[i,0]
                with torch.no_grad():
                    if j==0:
                        replay=sample_chain(head,z,aux,case['token'],noise=0)[1].cpu().numpy()
                        assert np.max(abs(replay-plans[j,0,0]))<2e-4
                    if i in teacher:targets[j,0]=head.norm_odo(torch.tensor(plans[j,0,0],device='cuda')).cpu().numpy()
                    states,generated=candidate_chains(head,z,aux,mask,torch.tensor(delta[j,1:],device='cuda'),case['token'])
                    plans[j,1:]=generated.cpu().numpy()
                    if i in teacher:targets[j,1:]=states[:,0].cpu().numpy()
                metric=case['metric_cache'];legacy='/mnt/sjc_workspace/ReCogDrive/'
                if metric.startswith(legacy):metric=str(W/metric[len(legacy):])
                record=[dict(arm=str(k),seed_index=n,trajectory=plans[j,k,n].tolist()) for k in range(1,count) for n in range(5)]
                jobs.append((j,scoring.submit(score,dict(token=case['token'],metric_cache=metric,metric_sha256=sha(metric),
                    scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=record))))
            for j,future in jobs:
                feedback=future.result(timeout=3600);assert len(feedback)==(count-1)*5
                for row in feedback:values[j,int(row['arm']),int(row['seed_index'])]=[row['score'][f] for f in FIELDS]
            assert all(np.isfinite(x).all() for x in [plans,values,delta,targets])
            artifact=npz(destination/'OUTPUTS.npz',indices=np.array(batch),trajectories=plans,components=values,delta=delta,teacher_final=targets,is_teacher=np.array([i in teacher for i in batch]))
            atomic(destination/'COMPLETE.json',dict(status='COMPLETE_B13_K1_FEEDBACK_CHUNK',time=stamp(),result=artifact,
                scope=a.scope,scenes=len(batch),candidate_menu=menu,Base_reused_exactly=True,stage=stage),True)
            atomic(folder/'LIVE.json',dict(time=stamp(),done=first+len(batch),total=len(ids),seconds=time.monotonic()-start))
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_K1_FEEDBACK_RANK',time=stamp(),rank=a.rank,world=a.world,
        scope=a.scope,scenes=len(ids),chunks=(len(ids)+31)//32),True)


def pool(a):
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=root(a.scope)/f'pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
    for j in range(64):
        rank=a.pool*64+j
        if (root(a.scope)/f'workers/{rank:03d}/COMPLETE.json').exists():continue
        log=(folder/f'rank{rank:03d}.log').open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT)
        children.append((child,log,rank))
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,returncode=rc))
    assert not errors,errors
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_K1_FEEDBACK_POOL',time=stamp(),scope=a.scope,pool=a.pool),True)


def chunks(scope,world):
    for rank in range(world):
        folder=root(scope)/f'workers/{rank:03d}';receipt=read(folder/'COMPLETE.json')
        for j in range(receipt['chunks']):yield read(folder/f'chunks/{j:04d}/COMPLETE.json')


def gate(a):
    check_code();import numpy as np
    manifest=read(BASE/'CASES.json');stage=source(a.scope);menu=specs(stage);count=len(menu)+1
    ids=manifest['CAL_indices'] if stage=='INNER' else manifest['teacher_indices']
    ids=ids[:1] if a.scope.startswith('DSW') else manifest['CAL_indices'][:64] if stage=='INNER' else read(ROOT/'stage2_strength/L15/CASES.json')['engineering_panel']
    actual=[]
    for proof in chunks(a.scope,1 if a.scope.startswith('DSW') else 64):
        with np.load(proof['result']['path']) as z:
            actual+=z['indices'].tolist();assert z['components'].shape==(len(z['indices']),count,5,7)
            assert np.isfinite(z['components']).all() and np.isfinite(z['delta']).all()
            assert np.max(abs(z['delta'][:,0]))==0
    assert sorted(actual)==sorted(ids)
    atomic(root(a.scope)/'GATE.json',dict(status='PASS_B13_K1_FEEDBACK_DSW' if a.scope.startswith('DSW') else 'PASS_B13_K1_FEEDBACK_REAL16',time=stamp(),
        scope=a.scope,scenes=len(actual),offline_candidate_count=count,all_original_five_noise_streams=True),True)


def select(a):
    check_code();import numpy as np
    manifest=read(BASE/'CASES.json');ids=manifest['CAL_indices'];positions={v:j for j,v in enumerate(ids)};menu=specs('INNER')
    values=np.zeros((len(ids),len(menu)+1),np.float64);covered=np.zeros(len(ids),bool)
    for proof in chunks('CAL',64):
        with np.load(proof['result']['path']) as z:
            for j,i in enumerate(z['indices']):
                at=positions[int(i)];assert not covered[at];covered[at]=True
                values[at]=z['components'][j,:,0:3,0].mean(1)*100
    assert covered.all();weights=np.array(manifest['CAL_weights']);assert abs(weights.sum()-1)<1e-10
    rows=[]
    for j,item in enumerate(menu):
        gain=float(weights@(np.maximum(values[:,0],values[:,j+1])-values[:,0]));rows.append(dict(item,weighted_K1_Oracle_gain=gain,slot=j+1))
    selected={}
    for family,prefix in [('ot','ot_'),('mlp256','mlp256_'),('mlp512','mlp512_')]:
        row=max([r for r in rows if r['operator'].startswith(prefix)],key=lambda r:(r['weighted_K1_Oracle_gain'],r['operator']))
        result=dict(row)
        if family.startswith('mlp'):
            words=row['operator'].split('_');result.update(seed=int(words[1][1:]),updates=int(words[2][1:]))
        selected[family]=result
    matrix=npz(BASE/'CAL_MATRIX.npz',indices=np.array(ids),PDMS=values,weights=weights)
    atomic(BASE/'CAL_SELECTION.json',dict(status='FROZEN_B13_K1_PARAMETERS_BY_ORIGINAL_CAL',time=stamp(),selected=selected,
        rows=rows,source=matrix,calibration_scenes=2021,calibration_noise_indices=[0,1,2],selection_dose=1.5,
        no_TUNE_TEST_used=True,no_calibration_teacher_in_gradient=True),True)


def merge(a):
    check_code();import numpy as np
    manifest=read(BASE/'CASES.json');menu=specs('ALLTRAIN');teacher=np.array(manifest['teacher_indices']);where={int(i):j for j,i in enumerate(teacher)}
    states=np.zeros((len(teacher),len(menu)+1,8,3),np.float32);covered=np.zeros(115434,bool)
    out=BASE/'feedback/full/merged/v1';out.mkdir(parents=True,exist_ok=False)
    dd=np.lib.format.open_memmap(out/'DELTA.npy',mode='w+',dtype=np.float32,shape=(115434,len(menu)+1,384))
    pp=np.lib.format.open_memmap(out/'TRAJECTORIES.npy',mode='w+',dtype=np.float32,shape=(115434,len(menu)+1,5,8,3))
    vv=np.lib.format.open_memmap(out/'COMPONENTS.npy',mode='w+',dtype=np.float64,shape=(115434,len(menu)+1,5,7))
    for proof in chunks('full',512):
        with np.load(proof['result']['path']) as z:
            ids=z['indices'];assert not covered[ids].any();covered[ids]=True;dd[ids]=z['delta'];pp[ids]=z['trajectories'];vv[ids]=z['components']
            for j,i in enumerate(ids):
                if int(i) in where:assert z['is_teacher'][j];states[where[int(i)]]=z['teacher_final'][j]
    assert covered.all();dd.flush();pp.flush();vv.flush()
    teacher_artifact=npz(out/'TEACHER.npz',indices=teacher,final_states=states)
    atomic(BASE/'feedback/full/merged/COMPLETE.json',dict(status='COMPLETE_B13_K1_ALL_OFFLINE_ARM_FEEDBACK',time=stamp(),scenes=115434,
        menu=menu,delta_path=str(out/'DELTA.npy'),trajectory_path=str(out/'TRAJECTORIES.npy'),components_path=str(out/'COMPONENTS.npy'),teacher_final=teacher_artifact,
        this_superset_is_not_an_online_policy=True),True)
    for j,item in enumerate(menu):
        label='L'+str(item['dose']).replace('.','').removesuffix('0');name=item['operator']+'_'+label
        folder=BASE/'libraries'/name;folder.mkdir(parents=True,exist_ok=False);cols=[0,j+1]
        for filename,array in [('DELTA.npy',dd),('TRAJECTORIES.npy',pp),('COMPONENTS.npy',vv)]:
            path=folder/filename;target=np.lib.format.open_memmap(path,mode='w+',dtype=array.dtype,shape=(115434,2,*array.shape[2:]))
            for start in range(0,115434,2048):target[start:start+2048]=array[start:start+2048,cols]
            target.flush()
        artifact=npz(folder/'TEACHER.npz',indices=teacher,final_states=states[:,cols]);rows=[]
        for pop in ['TRAIN','TUNE','TEST']:
            # Select the score axis before the candidate list. With mixed
            # advanced indexing [:, cols, :, 0], NumPy moves candidates ahead
            # of scenes, silently producing (2,N,5) instead of (N,2,5).
            ids=manifest['indices'][pop];v=np.asarray(vv[ids,...,0])[:,cols,:].mean(2)*100
            assert v.shape==(len(ids),2)
            rows.append(dict(population=pop,scenes=len(ids),Base_PDMS=float(v[:,0].mean()),Oracle_PDMS=float(v.max(1).mean()),forced_expert_PDMS=float(v[:,1].mean())))
        atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_K1_SINGLE_EXPERT_FEEDBACK',time=stamp(),name=name,**item,K=1,scenes=115434,
            teacher_count=32768,teacher_final=artifact,delta_path=str(folder/'DELTA.npy'),trajectory_path=str(folder/'TRAJECTORIES.npy'),components_path=str(folder/'COMPONENTS.npy'),
            rows=rows,source=ref(BASE/'feedback/full/merged/COMPLETE.json'),superset_columns=cols,selection_scores_must_be_recomputed_for_two_candidates=True),True)
    atomic(BASE/'LIBRARIES_READY.json',dict(status='COMPLETE_B13_K1_FIFTEEN_SINGLE_EXPERT_LIBRARIES',time=stamp(),libraries=menu),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool','gate','select','merge']);p.add_argument('--scope',default='full');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--pool',type=int,default=0);a=p.parse_args();globals()[a.action](a)
