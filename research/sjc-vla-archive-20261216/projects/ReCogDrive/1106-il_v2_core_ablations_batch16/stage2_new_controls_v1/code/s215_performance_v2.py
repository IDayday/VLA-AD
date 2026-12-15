"""Reference raw-JPEG native-model latency, same 128 scenes and 16 replicas."""
from s215_common_v1 import *
import argparse,subprocess

def worker(a):
    setup('native_latency/'+a.scope+'/'+str(a.card),'native')
    import numpy as np,torch
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    model,cfg,audit=load_native();data=inputs()
    protocol_path=W/'1102-repair_framework_consolidation_batch13/stage7_deployment/PROTOCOL.json'
    panel=read(protocol_path);ids=panel['main_indices'];assert len(ids)==len(set(ids))==128
    if a.scope=='DSW':ids=ids[:2]
    formal=np.load(read(OUT/'generation/formal/COMPLETE.json')['arrays']['path'])
    known={int(i):j for j,i in enumerate(formal['indices'])}
    def execute(index):
        import io
        from PIL import Image
        row=data['rows'][index];disk_start=time.perf_counter()
        blobs=[Path(p).read_bytes() for p in row['images']];disk_ms=(time.perf_counter()-disk_start)*1000
        start=time.perf_counter();decoded=[]
        for blob in blobs:
            with Image.open(io.BytesIO(blob)) as im:x=np.asarray(im.convert('RGB').resize(tuple(cfg.image_size)),np.float32)/255.
            decoded.append(((x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1))
        image=np.stack(decoded);ego=np.array(row['ego11'],np.float32);pre=time.perf_counter()
        features=dict(image=torch.from_numpy(image)[None].pin_memory().cuda(non_blocking=True),
            ego_status=torch.from_numpy(ego)[None,None].cuda())
        torch.cuda.synchronize();ready=time.perf_counter();out=model(features)
        choice=int(out['pdm_score'].argmax(1).item());selected=out['proposals'][0,choice].cpu().numpy()
        torch.cuda.synchronize();end=time.perf_counter()
        return choice,selected,np.r_[np.array([end-start,pre-start,ready-pre,end-ready])*1000,disk_ms]
    times=[];choices=[];plans=[];reference={}
    with torch.inference_mode():
        for j in range(4 if a.scope=='DSW' else 32):execute(panel['warm_indices'][j%len(panel['warm_indices'])])
        torch.cuda.reset_peak_memory_stats()
        for repeat in range(2 if a.scope=='DSW' else 5):
            for index in ids:
                choice,plan,timing=execute(index)
                if index in reference:
                    assert choice==reference[index][0] and np.array_equal(plan,reference[index][1])
                else:reference[index]=(choice,plan.copy())
                if index in known:
                    j=known[index];assert choice==int(formal['choice'][j])
                    assert float(abs(plan-formal['selected'][j]).max())<2e-4
                times.append(timing);choices.append(choice);plans.append(plan)
            print('S215_RAW_REPEAT_COMPLETE',a.scope,a.card,repeat+1,flush=True)
            progress(len(times),len(ids)*(2 if a.scope=='DSW' else 5),'S215_native_raw_latency')
    folder=OUT/'performance'/a.scope/f'card{a.card:02d}';folder.mkdir(parents=True,exist_ok=False)
    p=folder/'TIMINGS_AND_OUTPUTS.npz';np.savez(p,indices=np.tile(ids,2 if a.scope=='DSW' else 5),
        milliseconds=np.asarray(times),choices=np.asarray(choices),trajectories=np.asarray(plans))
    quantiles=np.quantile(np.asarray(times)[:,0],[.5,.95]).tolist()
    save(folder/'COMPLETE.json',dict(status='PASS_S215_NATIVE_RAW_LATENCY_REPLICA',scenes=len(ids),requests=len(times),
        P50_ms=quantiles[0],P95_ms=quantiles[1],peak_allocated_GiB=torch.cuda.max_memory_allocated()/(1<<30),
        hardware=torch.cuda.get_device_name(0),scope=a.scope,card=a.card,arrays=ref(p),
        timing_columns=['end_to_end','raw_decode_resize_normalize','H2D','native_forward_and_selected_return','disk_read_excluded'],
        timing_boundary='raw JPEG bytes and vehicle state available -> selected native trajectory on host',
        raw_JPEG_decode_every_request=True,no_feature_input_cache=True,batch_size=1,native_four_views=True,
        no_ReCogDrive_or_nine_candidate_DiT=True,profile_has_no_parallel_overlap=True,
        timing_repetitions_are_not_diffusion_noises=True,model=audit,panel=ref(protocol_path),
        all_deterministic_repeats_and_available_TEST_reference_outputs_checked=True))
    print('S215_RAW_NATIVE_LATENCY_COMPLETE',a.scope,a.card,quantiles,flush=True)

def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');cpus=sorted(os.sched_getaffinity(0));assert len(devices)==16 and len(cpus)>=128
    folder=OUT/'performance/formal/launch';folder.mkdir(parents=True,exist_ok=False);jobs=[]
    try:
        for rank,device in enumerate(devices):
            f=(folder/f'card{rank:02d}.log').open('x');owned=cpus[8*rank:8*(rank+1)]
            def pin(ids=owned):os.sched_setaffinity(0,ids)
            p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope','formal','--card',str(rank)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),preexec_fn=pin,stdout=f,stderr=subprocess.STDOUT)
            jobs.append((p,f))
        while any(p.poll() is None for p,_ in jobs):
            assert all(p.poll() in [None,0] for p,_ in jobs)
            done=sum(640 for p in (OUT/'performance/formal').glob('card*/COMPLETE.json'))
            progress(done,10240,'S215_sixteen_independent_raw_latency_replicas');time.sleep(10)
        assert all(p.returncode==0 for p,_ in jobs)
    finally:
        for p,_ in jobs:
            if p.poll() is None:p.terminate()
        for p,f in jobs:p.wait();f.close()
    accept(a)

def accept(a):
    import numpy as np
    rows=[];first=None
    for card in range(16):
        path=OUT/'performance/formal'/f'card{card:02d}/COMPLETE.json';d=read(path)
        assert d['scenes']==128 and d['requests']==640 and d['raw_JPEG_decode_every_request'] and d['no_feature_input_cache']
        assert ref(d['arrays']['path'])==d['arrays'];z=np.load(d['arrays']['path'])
        if first is None:first={k:z[k].copy() for k in ['indices','choices','trajectories']}
        else:
            for k in first:assert np.array_equal(z[k],first[k]),(card,k)
        assert np.isfinite(z['milliseconds']).all() and (z['milliseconds']>0).all()
        assert abs(z['milliseconds'][:,1:4].sum(1)-z['milliseconds'][:,0]).max()<1e-6
        rows.append(dict(card=card,primary=card==0,source=ref(path),P50_ms=d['P50_ms'],P95_ms=d['P95_ms'],
            peak_allocated_GiB=d['peak_allocated_GiB'],hardware=d['hardware']))
    assert len({r['hardware'] for r in rows})==1
    save(OUT/'performance/ACCEPTANCE.json',dict(status='PASS_S215_NATIVE_RAW_LATENCY_16_REPLICAS',rows=rows,
        primary_card_predeclared=0,raw_128_scene_640_request_each=True,all_replica_outputs_bit_identical=True,
        reference_performance_not_extreme_optimization=True,no_overlap_assumed=True))
    print('S215_RAW_PERFORMANCE_ACCEPTED',rows[0],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','launch','accept']);p.add_argument('--scope',choices=['DSW','formal'],default='DSW');p.add_argument('--card',type=int,default=0)
    a=p.parse_args();globals()[a.action](a)
