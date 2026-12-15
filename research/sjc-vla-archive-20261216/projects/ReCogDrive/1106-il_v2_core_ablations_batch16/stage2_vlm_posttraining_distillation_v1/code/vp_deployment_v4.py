"""Original JPEG/state request -> one updated native G5; reference performance.

Never use frozen language inputs in timed calls. Full-language FP32 training
masters may be materialized once in their native BF16 inference leaves, with
exact trajectory checks. No LoRA merge/quantization/approximation is assumed.
"""
from vp_common_v2 import *
import argparse,io,fcntl,subprocess
from concurrent.futures import ThreadPoolExecutor

def protocol():
    source=W/'1106-il_v2_k32_cross_benchmark_evaluation/deployment_final_v2/PROTOCOL.json'
    return read(source),ref(source)

def source_for(a):
    if a.source:return Path(a.source)
    accepted=read(ROOT/'acceptance'/f'{a.experiment}_FULL_V1.json')
    evaluation=read(accepted['populations']['TEST']['source']['path'])
    return Path(evaluation['source_model']['path'])

def payload(case):
    start=time.perf_counter();jpeg=Path(case['images'][0]).read_bytes()
    return dict(case=case,jpeg=jpeg,storage_read_ms=(time.perf_counter()-start)*1000)

def worker(a):
    setup(f'deployment/{a.experiment}/{a.scope}/{a.rank}')
    import torch,numpy as np
    from PIL import Image
    from vp_model_v3 import Model,Masters,LoRA
    from model.utils.internvl_preprocess import load_image
    from b11_e2e_runtime import observations,prepare_vlm,Trace,CrossKV
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    proof=source_for(a);modelproof=read(proof);weight=modelproof.get('weights',modelproof.get('checkpoint'));assert weight
    saved=torch.load(weight['path'],map_location='cpu',weights_only=False,mmap=True)
    if 'config' not in saved:saved['config']=read(ROOT/'configs'/f'{a.experiment}.json')
    model=Model(saved['config']);model.restore_actor(saved['actor']);model.eval().requires_grad_(False)
    if model.reference is not None:model.head.old_policy=None;model.reference=None
    training_reference_removed=True
    model.frozen=[(p,p._version) for p in model.parameters()]
    import gc;gc.collect();torch.cuda.empty_cache()
    panel,panelref=protocol();cases={r['index']:r for r in panel['cases']}
    scope=ROOT/'deployment_v4'/a.experiment/a.scope/f'card{a.rank:02d}';scope.mkdir(parents=True,exist_ok=True)
    active={'trace':None,'validation_hidden':None,'validation_aux':None};vision=model.backbone.model.vision_model;oldvision=vision.forward
    def visual(*args,**kwargs):
        if active['trace'] is None:return oldvision(*args,**kwargs)
        with active['trace'].device('recogdrive_visual'):return oldvision(*args,**kwargs)
    vision.forward=visual
    kv=CrossKV(model.head)
    def raw_run(value,fast,keep=False):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();trace=Trace();active['trace']=trace
        with torch.no_grad():
            with trace.host('preprocessing'):
                front=Image.open(io.BytesIO(value['jpeg'])).convert('RGB');features,aux,_=observations(value['case'])
                pixels=load_image(np.asarray(front),max_num=12)
                host,flags=prepare_vlm(model.backbone,features,pixels);aux=aux.pin_memory()
            with trace.device('input_transfer'):
                inputs={k:v.cuda(non_blocking=True) for k,v in host.items()};aux=aux.cuda(non_blocking=True)
            with trace.device('recogdrive_vlm_total'):
                hidden=model.backbone.model(**inputs,image_flags=flags,use_cache=False,output_hidden_states=False,return_dict=True).logits.float()
            with trace.device('native_final_G5'):
                kv.begin(fast);plan=model.trajectory(hidden,aux,value['case']['token'],0);hits=kv.hits;kv.end()
            with trace.device('output_transfer'):output=plan.cpu().numpy()
        timing=trace.finish();active['trace']=None
        if keep:active.update(validation_hidden=hidden,validation_aux=aux)
        timing.update(index=value['case']['index'],trajectory=output.tolist(),storage_read_ms=value['storage_read_ms'],cross_KV_hits=hits)
        return timing
    # Compare native reference before any materialization, then materialize full
    # training masters once; the BF16 cast is identical to each original call.
    checkids=panel['pilot_indices'][:4] if a.scope=='DSW' else panel['pilot_indices'][:8]
    references={i:raw_run(payload(cases[i]),False)['trajectory'] for i in checkids}
    packed=0
    for name,module in list(model.backbone.named_modules()):
        if not isinstance(module,Masters):continue
        with torch.no_grad():
            for k,master,dtype in zip(module.names,module.masters,module.dtypes):getattr(module.base,k).copy_(master.to(dtype))
        parent,leaf=name.rsplit('.',1);model.backbone.get_submodule(parent).__setattr__(leaf,module.base);packed+=1
    # Drop training-master references after replacing all leaf wrappers.
    # The pre-pack frozen audit list otherwise retains about 5 GiB of masters.
    if packed:del master
    model.frozen=[(p,p._version) for p in model.parameters()]
    import gc;gc.collect();torch.cuda.empty_cache()
    checks=[];fast=True
    for i in checkids:
        row=raw_run(payload(cases[i]),True);error=float(np.abs(np.array(row['trajectory'])-np.array(references[i])).max())
        checks.append(dict(index=i,optimized_vs_original_max_error=error));fast=fast and error==0.
    # If exact within-call KV reuse changes outputs, retain ordinary recompute.
    if not fast:
        for i in checkids:
            row=raw_run(payload(cases[i]),False);assert np.array_equal(np.array(row['trajectory']),np.array(references[i]))
    indices=panel['main_indices'][:2] if a.scope=='DSW' else panel['main_indices'];validation=[];generation=modelproof.get('engineering_only',False) or modelproof['status']=='PASS_VLM_DSW_ENGINEERING'
    for i in indices:
        row=raw_run(payload(cases[i]),fast,keep=not generation)
        if not generation:
            accepted=read(ROOT/'acceptance'/f'{a.experiment}_FULL_V1.json');evalproof=Path(accepted['populations']['TEST']['source']['path'])
            pp=read(evalproof.parent/'generation/cases'/cases[i]['token']/'COMPLETE.json');expected=np.load(pp['array']['path'])[0]
            error=float(np.abs(np.asarray(row['trajectory'])-expected).max());assert error==0.,(i,error)
            errors=[error];plans=np.load(pp['array']['path'])
            with torch.no_grad():
                for n in range(1,5):
                    kv.begin(fast);other=model.trajectory(active['validation_hidden'],active['validation_aux'],cases[i]['token'],n).float().cpu().numpy();kv.end()
                    e=float(np.abs(other-plans[n]).max());assert e==0.,(i,n,e);errors.append(e)
            active.update(validation_hidden=None,validation_aux=None)
            validation.append(dict(index=i,max_difference_from_full_evaluation=max(errors),per_noise_errors=errors))
        else:validation.append(dict(index=i,engineering_only=True))
    if a.scope=='DSW':
        save(scope/'COMPLETE.json',dict(status='PASS_VLM_ORIGINAL_IMAGE_DEPLOYMENT_DSW',source=ref(proof),checks=checks,validation=validation,
            packed_full_leaves=packed,exact_KV_cache=fast,no_feature_cache_input=True,not_a_latency_result=True))
        print('VLM_RAW_DEPLOYMENT_DSW_PASS',a.experiment,flush=True);return
    warm=[raw_run(payload(cases[panel['warm_indices'][i%16]]),fast)['end_to_end_ms'] for i in range(32)]
    records=[]
    with ThreadPoolExecutor(1) as loader:
        for rep in range(5):
            order=np.random.default_rng(2026111380+rep).permutation(indices).tolist();future=loader.submit(payload,cases[order[0]])
            for j,i in enumerate(order):
                start=time.perf_counter();value=future.result();wait=(time.perf_counter()-start)*1000
                if j+1<len(order):future=loader.submit(payload,cases[order[j+1]])
                row=raw_run(value,fast);row.update(repetition=rep,input_wait_ms=wait);records.append(row)
                if len(records)%16==0:
                    save(scope/'LIVE.json',dict(completed=len(records),total=640,time=stamp()),replace=True)
                    progress(len(records),640,'raw_VLM_deployment_'+a.experiment)
    times=np.array([r['end_to_end_ms'] for r in records]);summary=dict(P50_ms=float(np.median(times)),P95_ms=float(np.quantile(times,.95)),
        peak_allocated_GiB=max(r['peak_allocated_bytes'] for r in records)/2**30,peak_reserved_GiB=max(r['peak_reserved_bytes'] for r in records)/2**30)
    artifact=scope/'TIMINGS.json';save(artifact,dict(records=records))
    save(scope/'COMPLETE.json',dict(status='PASS_UPDATED_VLM_RAW_DEPLOYMENT_REFERENCE',experiment=a.experiment,source=ref(proof),panel=panelref,
         scenes=128,requests=640,repetitions=5,summary=summary,timings=ref(artifact),warmup_ms=warm,validation=validation,pilots=checks,
         packed_full_leaves=packed,obsolete_training_master_references_removed=True,exact_within_call_KV_cache=fast,no_LoRA_merge_or_quantization=True,RL_training_reference_removed=training_reference_removed,
         original_JPEG_decode_every_request=True,no_cached_features_or_trajectories_as_input=True,
         timing_boundary='available JPEG bytes and vehicle states to trajectory on host; storage IO and prefetch wait recorded separately',
         nested_visual_and_VLM_intervals_not_additive=True,hardware=dict(device=torch.cuda.get_device_name(0),torch=torch.__version__,node=os.getenv('HOSTNAME'))))
    print('VLM_RAW_DEPLOYMENT_REFERENCE_COMPLETE',a.experiment,summary,flush=True)

def dsw(a):
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);assert a.scope=='DSW';worker(a)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['worker','dsw']);p.add_argument('--experiment',required=True)
    p.add_argument('--source',default='');p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0)
    a=p.parse_args();globals()[a.mode](a)
