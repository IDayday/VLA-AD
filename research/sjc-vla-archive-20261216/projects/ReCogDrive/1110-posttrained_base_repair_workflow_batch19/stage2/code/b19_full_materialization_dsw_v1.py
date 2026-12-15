"""Measure exact full-language frozen inference before/after materialization."""
from b19_common import *
import argparse, fcntl, resource


def main(branch):
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        setup('full_materialization/'+branch)
        import torch, numpy as np
        from b19_source_actor_v1 import load_source
        from b19_source_actor_v2 import materialize
        from b19_fast_inputs_v1 import FastInputs
        torch.set_num_threads(1)
        assert torch.cuda.device_count()==1
        model, old, chosen=load_source(branch)
        assert model.cfg['language_scope']=='FULL'
        reader=FastInputs.__new__(FastInputs);reader.cases=old.cases;del old
        meta=read(NV/'resources/DATA.json')
        hard=[c['global_index'] for c in read(branch_root(branch)/'pairs/CASES.json')['cases'][:4]]
        ids=list(dict.fromkeys(hard+meta['indices']['TRAIN'][:40]))[:32]
        folder=ROOT/'engineering/full_materialization_dsw_v1'/branch
        folder.mkdir(parents=True,exist_ok=False)
        save(folder/'CASES.json',dict(indices=ids,population='TRAIN',frozen_input_microbenchmark_not_raw_image_end_to_end=True))
        items=[reader.one(dict(meta['rows'][i],domain='REAL',identity='REAL|'+meta['rows'][i]['token'])) for i in ids]

        def forward(item):
            h,_=model.hidden(item['features'])
            return model.head.feature_encoder(h)[0].float().cpu().numpy()

        reference={};measurements=[]
        with torch.inference_mode():
            for item in items[:2]:forward(item)
            torch.cuda.synchronize()
            for repeat in range(2):
                torch.cuda.reset_peak_memory_stats();cpu=time.process_time();began=time.monotonic();hashes={}
                for i,item in zip(ids,items):hashes[str(i)]=hashlib.sha256(forward(item).tobytes()).hexdigest()
                torch.cuda.synchronize()
                if not reference:reference=hashes
                else:assert hashes==reference
                measurements.append(dict(mode='original_per_call_masters',repeat=repeat,seconds=time.monotonic()-began,
                    process_CPU_seconds=time.process_time()-cpu,peak_GiB=torch.cuda.max_memory_allocated()/2**30))
            before_memory=torch.cuda.memory_allocated()/2**30
            packed=materialize(model);assert packed>0
            after_memory=torch.cuda.memory_allocated()/2**30
            for item in items[:2]:forward(item)
            torch.cuda.synchronize()
            for repeat in range(2):
                torch.cuda.reset_peak_memory_stats();cpu=time.process_time();began=time.monotonic();hashes={}
                for i,item in zip(ids,items):hashes[str(i)]=hashlib.sha256(forward(item).tobytes()).hexdigest()
                torch.cuda.synchronize();assert hashes==reference
                measurements.append(dict(mode='materialized_once',repeat=repeat,seconds=time.monotonic()-began,
                    process_CPU_seconds=time.process_time()-cpu,peak_GiB=torch.cuda.max_memory_allocated()/2**30))
        model.verify()
        proof=dict(status='PASS_DSW_EXACT_FULL_LANGUAGE_MASTER_MATERIALIZATION',branch=branch,source=ref(branch_root(branch)/'base/SOURCE_SELECTION_V1.json'),
            cases=ref(folder/'CASES.json'),packed_full_leaves=packed,measurements=measurements,
            allocation_before_GiB=before_memory,allocation_after_GiB=after_memory,
            post384_all32_TRAIN_hashes_exact=True,preloaded_frozen_language_input_scope=True,
            no_LoRA_merge_no_new_quantization_no_actor_checkpoint_change=True,not_formal16_or_raw_image_latency=True,
            source_loader=ref(ROOT/'code/b19_source_actor_v2.py'),time=stamp())
        save(ROOT/'acceptance/FULL_LANGUAGE_MATERIALIZATION_DSW_V1.json',proof)
        print('B19_S2_FULL_MATERIALIZATION_DSW_PASS',json.dumps(proof),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
