"""DSW functional/performance check before using the lighter cache input reader."""
from b19_common import *
import argparse,fcntl

def main(branch):
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup('stage2/input_profile/'+branch)
        import torch,numpy as np
        from b19_source_actor_v1 import load_source
        from b19_fast_inputs_v1 import FastInputs
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        model,old,chosen=load_source(branch);fast=FastInputs();data=read(NV/'resources/DATA.json')
        ids=[x['global_index'] for x in read(branch_root(branch)/'pairs/CASES.json')['cases'][:4]]+data['indices']['TRAIN'][:4]
        timings=[];checks=[]
        with torch.inference_mode():
            for i in ids:
                row=dict(data['rows'][i],domain='REAL',identity='REAL|'+data['rows'][i]['token'])
                # Both paths are warmed; repeated ABBA order reduces simple cache-order bias.
                for method in ['original','fast','fast','original']:
                    clock=time.monotonic();item=(old if method=='original' else fast).one(row);read_ms=(time.monotonic()-clock)*1000
                    torch.cuda.synchronize();clock=time.monotonic();begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    begin.record();h,_=model.hidden(item['features']);post=model.head.feature_encoder(h)[0];end.record();end.synchronize()
                    wall_ms=(time.monotonic()-clock)*1000;cuda_ms=begin.elapsed_time(end)
                    value=post.float().cpu().numpy()
                    if method=='original':reference=value.copy();mask=item['mask'].numpy().copy();aux=item['aux'].numpy().copy()
                    else:
                        assert np.array_equal(reference,value) and np.array_equal(mask,item['mask'].numpy()) and np.array_equal(aux,item['aux'].numpy())
                        checks.append(dict(index=i,post_max_error=0.,mask_aux_exact=True))
                    timings.append(dict(index=i,method=method,CPU_input_read_ms=read_ms,condition_wall_ms=wall_ms,CUDA_stream_ms=cuda_ms))
        summary={}
        for method in ['original','fast']:
            subset=[x for x in timings if x['method']==method]
            summary[method]={key:dict(mean=float(np.mean([x[key] for x in subset])),P50=float(np.median([x[key] for x in subset])),P95=float(np.percentile([x[key] for x in subset],95))) for key in ['CPU_input_read_ms','condition_wall_ms','CUDA_stream_ms']}
        save(ROOT/'acceptance/FAST_LANGUAGE_INPUT_DSW_V1.json',dict(status='PASS_DSW_FAST_EXACT_LANGUAGE_INPUT_READER',branch=branch,
            chosen=chosen,checks=checks,timings=timings,summary=summary,world=1,not_actual16=True,
            peak_GiB=torch.cuda.max_memory_allocated()/2**30,
            interpretation='Small warmed engineering panel; CUDA-stream time is not SM utilization; real16 cache gate remains mandatory',
            omitted_reads=['unused old IL final1536 output','GT label','old expert delta and teacher trajectories'],time=stamp()))
        print('B19_S2_FAST_INPUT_DSW_PASS',json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
