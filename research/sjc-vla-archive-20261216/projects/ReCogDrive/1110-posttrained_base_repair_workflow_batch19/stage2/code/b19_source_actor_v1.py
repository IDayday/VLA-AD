"""Exact source execution graph; no adapter merging, dtype changes or training references."""
from b19_common import *

def load_source(branch):
    import torch,copy
    sys.path.insert(0,str(ROOT/'frozen/vlm_v1'))
    from vp_model_v3 import Model,Reader
    chosen=read(branch_root(branch)/'base/SOURCE_SELECTION_V1.json')['chosen']
    assert ref(chosen['weights']['path'])==chosen['weights']
    saved=torch.load(chosen['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
    cfg=copy.deepcopy(saved['config']);cfg.pop('continuation_tail',None)
    # Only suppress the unused training-only original-IL reference actor and reward callback.
    # The actor parameter set, language wrappers, projector and G remain identical.
    if cfg['kind']=='GRPO':cfg['kind']='REPAIR_DEPLOY'
    model=Model(cfg);model.restore_actor(saved['actor']);model.eval().requires_grad_(False)
    assert model.reference is None
    reader=Reader();return model,reader,chosen

def row(index):
    d=read(NV/'resources/DATA.json')['rows'][index]
    return dict(d,domain='REAL',identity='REAL|'+d['token'])
