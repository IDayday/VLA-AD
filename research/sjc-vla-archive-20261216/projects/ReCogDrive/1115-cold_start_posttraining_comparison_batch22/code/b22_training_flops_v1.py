"""Short DSW production-shaped native graphs, excluding diagnostic extra gradients."""
from b22_common_v1 import *
import concurrent.futures,contextlib,fcntl,multiprocessing

def main():
    setup('training_FLOPs_DSW')
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    import torch
    from b22_model_v1 import Model,Reader
    from b22_counter_v2 import CounterMode
    from b22_v2_cpu_v1 import initialize
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows={};inputs=ROOT/'engineering/training_inputs_v1/COMPLETE.json'
    for kind in ['SFT','GRPO']:
        reader=Reader('B22-'+kind+'-NAT',engineering=inputs);ids=read(inputs)['current_indices'][1:2]
        context=concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) if kind=='GRPO' else contextlib.nullcontext(None)
        with context as pool:
            model=Model(dict(kind=kind),reader,pool);params=[p for p in model.parameters() if p.requires_grad]
            optimizer=torch.optim.AdamW(params,lr=1e-5,betas=(.9,.999),weight_decay=.01)
            item=reader.batch(ids,GT=kind=='SFT')
            with torch._dynamo.config.patch(disable=True):
                with CounterMode() as anchor_counter:model.prepare_context(ids,0,'FLOPs_short_probe')
                # Initialize optimizer moments outside the reported steady graph;
                # allocation/copy has no matrix arithmetic and remains explicit.
                loss=model(item);loss.backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
                with CounterMode() as native_counter:
                    loss=model(item);(loss*.25).backward()
                with CounterMode() as clip_counter:
                    torch.nn.utils.clip_grad_norm_(params,1.)
                with CounterMode() as optimizer_counter:optimizer.step()
            entries=dict(scene_forward_backward=native_counter.result(),gradient_clip=clip_counter.result(),optimizer=optimizer_counter.result())
            if kind=='GRPO':entries['anchors']=anchor_counter.result();entries['anchor_count']=model.context_statistics['unique_anchor_scenes']
            assert all(not d['formula_errors'] for d in entries.values() if isinstance(d,dict))
            rows[kind]=dict(entries=entries,trainable_parameters=model.manifest['trainable_parameters'],
                AMP_loss_scaling_unscaling_scalar_addition_per_update=dict(parameter_elements=33739011,scale_multiplication_per_micro_loss=1),
                actual_per_scene_microbatch=1,actual_native_group_size=8 if kind=='GRPO' else 1,
                no_extra_policy_or_reference_gradient_probes_in_counts=True)
            print('B22_PRODUCTION_SHAPED_FLOPs_COUNT',kind,flush=True)
            del model,optimizer,params,item;torch.cuda.empty_cache()
    save(ROOT/'acceptance/TRAINING_FLOPS_CALIBRATION_V1.json',dict(status='PASS_B22_PRODUCTION_SHAPED_NATIVE_FLOPS_PROBE',time=stamp(),
        rows=rows,MAC_equals_two_FLOPs=True,communication_and_RNG_hardware_instructions_excluded=True,not_hardware_measurements=True))

if __name__=='__main__':main()
