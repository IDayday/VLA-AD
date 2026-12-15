"""Fresh IL synthetic conditions plus Base feedback inputs or fixed-bank G5/A3 plans."""
from s215_common_v1 import *
import argparse,subprocess,socket

def population(domain,scope):
    from synthetic_cache_v1 import source_rows
    rows,path=source_rows(argparse.Namespace(domain=domain,scope='DSW' if scope=='DSW' else 'formal'))
    if scope=='DSW':rows=rows[:1]
    if scope=='real16':rows=rows[:64]
    return rows,path

def output_folder(scope,domain):
    return ROOT/('synthetic_generation_v1' if scope=='formal' else 'synthetic_generation_v3')/scope/domain

def worker(a):
    from synthetic_il_inputs_v1 import CurrentILRawEncoder
    encoder=CurrentILRawEncoder();identity=encoder.verify_released_head()
    import numpy as np,torch
    from b10_driver_teacher import sample_chain,random_stream
    sys.path.insert(0,str(B16/'frozen/feedback_v1'));from b16_cross_kv import CrossKV
    torch.set_num_threads(1);kv=CrossKV(encoder.head)
    baseline=read(B16/'resources/NEW_BASELINE.json');rows,source=population(a.domain,a.scope)
    bank=np.load(read(baseline['feedback']['path'])['arrays']['delta'],mmap_mode='r')[0].copy()
    assert bank.shape==(33,384) and not bank[0].any()
    auxiliary=None
    if a.domain=='SimScale':
        from b13_il_core import make_model
        cfg=read(baseline['config']['path']);auxiliary=make_model(cfg).cuda().eval().requires_grad_(False)
        assert ref(baseline['auxiliary']['path'])==baseline['auxiliary']
        saved=torch.load(baseline['auxiliary']['path'],map_location='cpu',weights_only=False)
        auxiliary.bridge.load_state_dict(saved['bridge'],strict=True);auxiliary.set_calls(3)
    folder=output_folder(a.scope,a.domain);reviews=[];selected=list(range(len(rows)))[a.rank::a.world]
    for ordinal,index in enumerate(selected):
        row=rows[index];token=row['token'];dest=folder/'cases'/token
        if (dest/'COMPLETE.json').exists():
            prior=read(dest/'COMPLETE.json');assert prior['raw']==row['raw'];continue
        pack,proof=encoder.encode(row,strict=a.scope=='DSW');assert pack['token']==token
        z=torch.from_numpy(pack['z']).cuda()[None];mask=torch.from_numpy(pack['mask']).cuda();aux=torch.from_numpy(pack['aux']).cuda()[None]
        count=33 if a.domain=='SimScale' else 1;plans=np.empty((count,5,8,3),np.float32)
        plans[0,0]=pack['Base_S0']
        with torch.no_grad():
            for k in range(count):
                edited=z+mask[None,:,None].float()*torch.from_numpy(bank[k]).cuda()[None,None]
                for noise in range(5):
                    if k==0 and noise==0:continue
                    kv.begin(True)
                    try:plans[k,noise]=sample_chain(encoder.head,edited,aux,token,noise=noise)[1].cpu().numpy()
                    finally:kv.end()
            predicted=None;probe=None
            if auxiliary is not None:
                initial,increments=random_stream(token,noise=0);probe=torch.stack([initial[0]]+[x[0] for x in increments])
                predicted=auxiliary(dict(z=z,mask=mask[None],aux=aux,delta=torch.from_numpy(bank).cuda()[None],probe=probe[None]))['trajectory'][0].cpu().numpy()
        assert np.isfinite(plans).all()
        values={k:v for k,v in pack.items() if k not in ['token','Base_S0']}
        values.update(G5_actual=plans)
        if predicted is not None:values.update(A3_prediction_S0=predicted,probe_S0=probe.cpu().numpy(),delta=bank)
        dest.mkdir(parents=True,exist_ok=True);target=dest/'NEUTRAL_MODEL_INPUTS.npz';assert not target.exists();np.savez(target,**values)
        comparison=None;old=read(ROOT/'synthetic_il_engineering_v1'/a.domain/'COMPLETE.json')
        if token==old['token']:
            fixture=np.load(old['arrays']['path']);expected=fixture['G5_actual'][:count]
            maximum=float(abs(plans-expected).max());assert maximum<2e-4,(a.domain,maximum)
            zerr=float(abs(pack['z']-fixture['z']).max());assert zerr==0.
            comparison=dict(previous_independent_current_IL_fixture=ref(ROOT/'synthetic_il_engineering_v1'/a.domain/'COMPLETE.json'),
                hidden_error=zerr,maximum_G_trajectory_error=maximum)
            if predicted is not None:
                ae=float(abs(predicted-fixture['A3_prediction_S0']).max());assert ae<2e-4;comparison['A3_error']=ae
            reviews.append(comparison)
        save(dest/'COMPLETE.json',dict(status='COMPLETE_FRESH_CURRENT_IL_SYNTHETIC_MODEL_INPUTS',domain=a.domain,
            token=token,index=index,raw=row['raw'],source_row=row,eligibility=ref(source),arrays=ref(target),proof=proof,
            IL_head_identity=identity,five_noises=True,candidates=count,main_A3=baseline['auxiliary'] if predicted is not None else None,
            bank=baseline['feedback'] if predicted is not None else None,old_fixture_comparison=comparison,
            source_ancestry_weight=row['ancestor_variant_weight'],engineering_only=a.scope!='formal',
            no_old_RL_hidden_or_labels=True,only_current_front_images=True,not_yet_scored_or_GT_optimized=True))
        progress(ordinal+1,len(selected),'synthetic_current_IL_raw_G5_A3_'+a.domain)
    save(folder/'workers'/f'rank{a.rank:03d}.json',dict(status='COMPLETE_SYNTHETIC_GENERATION_RANK',
        rank=a.rank,world=a.world,scenes=len(selected),identity=identity,engineering_only=a.scope!='formal',
        physical_device=os.environ.get('SYNTHETIC_PHYSICAL_DEVICE','DSW'),fixture_comparisons=reviews))
    print('SYNTHETIC_CURRENT_IL_GENERATION_RANK_READY',a.domain,a.rank,len(selected),flush=True)

def child_environment(device):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,PYTHONDONTWRITEBYTECODE='1')
    env.pop('COMPUTE_POOL_RUN_DIR',None)
    return env

def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    if a.scope=='formal':
        assert read(ROOT/'synthetic_generation_v3/real16'/a.domain/'REAL16_ACCEPTANCE_V3.json')['status']=='PASS_CURRENT_IL_SYNTHETIC_ACTUAL16_FOUR_INFERENCE_PER_CARD'
    per=4;total_local=16*per;total_world=total_local*a.shards
    folder=output_folder(a.scope,a.domain)
    out=folder/f'launch{a.shard:02d}_progress_v3';out.mkdir(parents=True,exist_ok=False);jobs=[]
    try:
        for local in range(total_local):
            rank=a.shard*total_local+local
            completed=folder/'workers'/f'rank{rank:03d}.json'
            if completed.exists():
                prior=read(completed);assert prior['world']==total_world and prior['rank']==rank;continue
            handle=(out/f'rank{rank:03d}.log').open('x');device=devices[local//per]
            env=child_environment(device);env['SYNTHETIC_PHYSICAL_DEVICE']=device
            cmd=[sys.executable,'-u','-B',str(Path(__file__)),'worker','--domain',a.domain,'--scope',a.scope,'--rank',str(rank),'--world',str(total_world)]
            jobs.append((subprocess.Popen(cmd,env=env,stdout=handle,stderr=subprocess.STDOUT),handle,rank))
        while any(p.poll() is None for p,_,_ in jobs):
            errors=[dict(rank=r,returncode=p.returncode) for p,_,r in jobs if p.poll() not in [None,0]]
            if errors:raise RuntimeError(errors)
            complete=total_local-len(jobs)+sum(p.poll()==0 for p,_,_ in jobs);progress(complete,total_local,'synthetic_inference_processes_'+a.domain);time.sleep(15)
        assert all(p.returncode==0 for p,_,_ in jobs)
        save(out/'COMPLETE.json',dict(status='COMPLETE_SYNTHETIC_CURRENT_IL_16GPU_SHARD',
            domain=a.domain,scope=a.scope,world=total_world,local_processes=total_local,
            actual_processes_started=len(jobs),reused_completed_ranks=total_local-len(jobs),
            inference_processes_per_GPU=per,no_stacked_training=True,all_local_ranks_complete=True))
    finally:
        for child,_,_ in jobs:
            if child.poll() is None:child.terminate()
        for child,handle,_ in jobs:
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            handle.close()

def merge(a):
    rows,source=population(a.domain,a.scope);records=[];folder=output_folder(a.scope,a.domain)
    for index,row in enumerate(rows):
        path=folder/'cases'/row['token']/'COMPLETE.json';d=read(path);assert d['raw']==row['raw'] and d['index']==index
        assert ref(d['arrays']['path'])==d['arrays'];records.append(ref(path))
    save(folder/'COMPLETE.json',dict(status='READY_FULL_CURRENT_IL_SYNTHETIC_CONDITIONS_AND_PLANS',domain=a.domain,
        scenes=len(rows),records=records,source=ref(source),engineering_only=a.scope!='formal'))
    print('SYNTHETIC_CURRENT_IL_GENERATION_POPULATION_READY',a.domain,len(records),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','launch','merge']);p.add_argument('--domain',choices=['enterprise','SimScale'],required=True)
    p.add_argument('--scope',choices=['DSW','real16','formal'],default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args();globals()[a.action](a)
