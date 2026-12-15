"""Read actual native loss and train-mode stochastic modules, no training."""
from b22_optsft_common_v1 import *
def main():
    setup('optsft_native_inspect')
    import inspect,torch
    from b22_model_v2 import Model,Reader
    group='B22-SFT-NAT';cfg=read(PARENT/'configs'/group/'FORMAL_V1.json')
    model=Model(cfg,Reader(group));head=model.head
    drop=[dict(name=n,type=type(m).__name__,p=getattr(m,'p',None),training=m.training)
          for n,m in head.named_modules() if isinstance(m,torch.nn.Dropout)]
    cfgitems={k:v for k,v in vars(head.config).items() if 'drop' in k or 'sampling' in k or 'action' in k}
    source=Path(inspect.getsourcefile(type(head)))
    save(ROOT/'engineering/NATIVE_STOCHASTIC_INSPECTION_V1.json',dict(time=stamp(),
        actual_source=ref(source),forward_source=inspect.getsource(type(head).forward),
        sample_time_source=inspect.getsource(type(head).sample_time),dropout_modules=drop,
        config_fields=cfgitems,manifest=model.manifest,
        head_class=type(head).__name__,all_original_parameters_read_only=True,
        CPU_seconds=time.process_time(),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated()))
    print('B22_OPTSFT_NATIVE_INSPECTION',drop,cfgitems,flush=True)
if __name__=='__main__':main()
