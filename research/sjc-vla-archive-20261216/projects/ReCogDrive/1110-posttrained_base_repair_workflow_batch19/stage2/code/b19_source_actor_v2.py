"""Exact inference materialization of frozen full-language training masters.

Each former functional_call used master.to(original_dtype). Copy precisely
those values once into its original leaf; no LoRA merging or quantization.
The original actor checkpoints and all submitted inference code stay intact.
"""
from b19_source_actor_v1 import load_source as original_load_source


def materialize(model):
    import torch, gc
    from vp_model_v3 import Masters
    packed = 0
    for name, module in list(model.backbone.named_modules()):
        if not isinstance(module, Masters):
            continue
        with torch.no_grad():
            for key, master, dtype in zip(module.names, module.masters, module.dtypes):
                getattr(module.base, key).copy_(master.to(dtype))
        parent, leaf = name.rsplit('.', 1)
        model.backbone.get_submodule(parent).__setattr__(leaf, module.base)
        packed += 1
    if packed:
        del master
        model.frozen = [(p, p._version) for p in model.parameters()]
        gc.collect()
        torch.cuda.empty_cache()
        assert not any(isinstance(m, Masters) for m in model.backbone.modules())
    model.eval().requires_grad_(False)
    model.verify()
    return packed


def load_source(branch):
    model, reader, chosen = original_load_source(branch)
    model._b19_materialized_full_leaves = materialize(model)
    return model, reader, chosen
