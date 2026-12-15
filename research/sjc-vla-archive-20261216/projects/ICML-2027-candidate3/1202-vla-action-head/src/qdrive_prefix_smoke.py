"""Compare the prefix to the author's direct prefill on real TRAIN/TUNE observations."""

import argparse
import hashlib
from pathlib import Path
import pickle
import statistics
from time import perf_counter

import numpy as np

from qdrive_prefix import QDrivePrefix, VERSION, configure_runtime, native_observation
from qdrive_prefix_inputs import STAGED,TASK,activate,load
from vlm_extract import checked_document


def parity(model,inputs,native):
    import torch

    author_seen={}
    def capture(module,args,output):
        author_seen['hidden']=output.last_hidden_state

    torch_inputs={name:v.to(model.device) for name,v in inputs.items()}
    layer=model.model.vlm.model.register_forward_hook(capture)
    try:
        expected_cache,expected_anchor=model.model._prefill(torch_inputs)
    finally:
        layer.remove()
    if not torch.equal(native.last_hidden_state,author_seen['hidden']):
        raise ValueError('The author native prefill and direct hidden capture differ')
    our_cache=model.model._scene_cache(native.past_key_values)
    if any(not torch.equal(a,b) for pair,ref in zip(our_cache,expected_cache,strict=True)
           for a,b in zip(pair,ref,strict=True)):
        raise ValueError('The author and captured native prefill use different KV values')
    ours=model.model._rope_positions(torch_inputs['input_ids'],torch_inputs['image_grid_thw'])[:,:,-1]
    if not torch.equal(ours,expected_anchor):
        raise ValueError('The last-prefix mRoPE positions differ')
    return {'normalized_hidden_exact':True,'native_planner_kv_exact':True,
            'full_attention_layers':len(expected_cache),'anchor':expected_anchor.cpu().flatten().tolist()}


def causal_fixture(model,case,author_inputs,dirpath):
    import torch
    from nav_input import observations

    history,*_=observations(case)
    allowed=('timestamp','token','scene_token','ego2global_translation','ego2global_rotation',
             'ego_dynamic_state','driving_command')
    isolated=[{**{k:f[k] for k in allowed},'cams':{cam:{'data_path':f['cams'][cam]['data_path']}
                   for cam in ('CAM_F0','CAM_L0','CAM_R0')}} for f in history]
    isolated.append({'timestamp':int(history[-1]['timestamp'])+500_000,'token':'unused-future'})
    path=dirpath/f'causal-control-{case["token"]}.pkl'
    with path.open('wb') as stream:
        pickle.dump(isolated,stream)
    clean,_=native_observation(case|{'raw_path':str(path),'frame_index':3})
    calculated=model.prepare(clean)
    if any(not torch.equal(a,calculated[k]) for k,a in author_inputs.items()):
        raise ValueError('Preprocessing changed after dropping annotations and future data')
    return True


def run(output,queries_per_split):
    configure_runtime(TASK/'cache/qdrive_prefix-runtime/smoke')
    activate()
    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    started=perf_counter()
    model=QDrivePrefix()
    torch.cuda.synchronize()
    cold=perf_counter()-started
    results=[]
    for split in ('TRAIN','TUNE'):
        rows=load(STAGED/f'{split}.json')['rows']
        indexes=np.linspace(0,len(rows)-1,queries_per_split,dtype=int)
        for order,idx in enumerate(indexes):
            case=rows[idx]
            torch.cuda.reset_peak_memory_stats()
            begin=perf_counter()
            scene,meta=native_observation(case)
            inputs=model.prepare(scene)
            encoded=model.from_inputs(inputs,return_hidden=order==0)
            torch.cuda.synchronize()
            total=perf_counter()-begin
            record={'split':split,'token':case['token'],'total_seconds':total,
                    'prompt_tokens':encoded['prompt_tokens'],'image_tokens':encoded['image_tokens'],
                    'prefix_shape':list(encoded['prefix'].shape),'history_frequency_hz':10,
                    'camera_clip':meta['camera_timestamps_us'],'dropped_camera_slot':meta['dropped_camera_slot'],
                    'fingerprint':hashlib.sha256(encoded['prefix'].tobytes()).hexdigest(),
                    'forward_peak_device_bytes':torch.cuda.max_memory_allocated()}
            if order==0:
                native=encoded.pop('native')
                record['native_hidden_shape']=list(native.last_hidden_state.shape)
                record['comparison']=parity(model,inputs,native)
                record['causal_fixture']=causal_fixture(model,case,inputs,TASK/'cache/qdrive_prefix-runtime/smoke')
                del native
            if not np.isfinite(encoded['prefix']).all():
                raise ValueError('Nonfinite Qwen native prefix')
            results.append(record)
            print(split,case['token'],record['prompt_tokens'],f'{total:.3f}s',flush=True)
    seconds=[r['total_seconds'] for r in results[1:]]
    materialized=67*2560*2
    rows_full=sum(len(load(STAGED/f'{split}.json')['rows']) for split in ('TRAIN','TUNE','TEST','NAVHARD'))
    budget={str(n):{'hours_16_at_dsw_per_card_rate':round(n*statistics.mean(seconds)/16/3600,3),
                    'prefix_bytes':n*materialized} for n in (4000,20000,103288,rows_full)}
    checked_document(output,{'status':'PASS_DSW_QDRIVE_DIRECT_PREFIX','version':VERSION,'rows':results,
                             'torch':str(torch.__version__),'cuda_abi':torch.version.cuda,
                             'model_load_seconds':cold,'warm_mean_seconds':statistics.mean(seconds),
                             'warm_median_seconds':statistics.median(seconds),
                             'warm_samples_per_second':len(seconds)/sum(seconds),
                             'peak_device_bytes':max(r['forward_peak_device_bytes'] for r in results),'budgets':budget})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--queries-per-split',type=int,default=6)
    args=p.parse_args()
    if args.queries_per_split<1:
        raise ValueError('Select at least one true query per split')
    run(args.output,args.queries_per_split)
