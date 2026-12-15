from cpt_common_v1 import *


def atomic_npy(path, value):
    import numpy as np
    path=Path(path)
    assert path.resolve().is_relative_to(ROOT.resolve()) and not path.exists()
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('wb') as stream:
        np.save(stream,value)
    os.link(temp,path)
    temp.unlink()
    return ref(path)
