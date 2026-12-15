"""Import the actual frozen K32 core, not an auxiliary ablation recipe."""
from b21_common_v1 import *

def native_setup(label,kind='legacy'):
    folder=ROOT/'frozen/main_train_v1'
    sys.path.insert(0,str(folder))
    import b13_common
    assert Path(b13_common.__file__).resolve().is_relative_to(folder)
    b13_common.TASKROOT=ROOT
    b13_common.environment('b21/'+label,kind)
    sys.path.insert(0,str(ROOT/'code'))

def core_config(name):
    cfg=dict(read(REPRO/'METHOD_SPEC.json')['config'])
    cfg.pop('engineering_recovery',None)
    cfg.update(name=name,workflow_root=str(ROOT/'engineering'/name))
    return cfg
