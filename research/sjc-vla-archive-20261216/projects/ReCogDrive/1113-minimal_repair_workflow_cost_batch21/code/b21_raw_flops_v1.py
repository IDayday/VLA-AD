"""One short raw-input probe, stage-separated dispatch formulas; never full-run profiling."""
from b21_native_setup_v1 import *

def main():
    native_setup('raw_short_flops_v1')
    import torch,numpy as np
    from b21_raw_prefix_v3 import Cases,Extractor
    from b21_flop_counter_v3 import CounterMode
    import b10_driver_teacher
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cases=Cases();index=cases.data['indices']['TRAIN'][0];case=cases.one(index);model=Extractor();model.one(case,base_noises=1)
    stages={};restores=[]
    def wrap(module,name):
        original=module.forward
        def forward(*args,**kwargs):
            with CounterMode() as counter:result=original(*args,**kwargs)
            stages.setdefault(name,[]).append(counter.result());return result
        module.forward=forward;restores.append((module,original))
    for module,name in [(model.backbone.model,'ReCogDrive_visual_and_VLM'),(model.head.feature_encoder,'interface_projection'),
                        (model.visual,'DrivoR_front_visual'),(model.hist,'DrivoR_frozen_ego')]:wrap(module,name)
    sample=b10_driver_teacher.sample_chain
    def chain(*args,**kwargs):
        with CounterMode() as counter:result=sample(*args,**kwargs)
        stages.setdefault('original_G5',[]).append(counter.result());return result
    b10_driver_teacher.sample_chain=chain
    try:
        with torch._dynamo.config.patch(disable=True):out,cost=model.one(case,base_noises=5)
    finally:
        b10_driver_teacher.sample_chain=sample
        for module,original in restores:module.forward=original
    assert len(stages['original_G5'])==5 and all(len(v)==1 for k,v in stages.items() if k!='original_G5')
    sums={k:dict(registered=sum(v['registered_kernel_FLOPs'] for v in values),estimated_scalar=sum(v['estimated_scalar_FLOPs'] for v in values)) for k,values in stages.items()}
    save(ROOT/'engineering/RAW_FLOPS_DSW_V1.json',dict(status='COMPLETE_B21_RAW_STAGE_SHORT_FLOPS_AWAIT_COVERAGE_AUDIT',time=stamp(),index=index,token=case['token'],
        stages=stages,stage_sums=sums,MAC_counts_as_two_FLOPs=True,input_shapes={k:list(v.shape) for k,v in out.items()},
        cost_of_short_probe_only=cost,not_a_full_run_profile=True,preprocessing_numpy_CPU_arithmetic_excluded_and_separate=True,
        no_original_weights_updated=True,original_output_noises=list(range(5)),not_exact_hardware_FLOPs=True))
    print('B21_RAW_SHORT_FLOPS_COLLECTED',sums,flush=True)

if __name__=='__main__':main()
