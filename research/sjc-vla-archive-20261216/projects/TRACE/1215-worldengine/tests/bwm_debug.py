import sys,os,runpy
from pathlib import Path
import numpy as np
r=Path(os.environ['WORLDENGINE_ROOT'])
sys.path.insert(0,str(r/'source/projects/BWM/scripts/generation_general'))
from utils import motion_validation as mv
validate=mv.validate_generated_motion
def check(trajs,validity,mask,limits,*args,**kw):
    reason=validate(trajs,validity,mask,limits,*args,**kw)
    dump=Path('reject-ego.npy')
    if not dump.exists():
        print('native motion',reason,trajs[0,[2,3,4,5,6,17,18,19,20],:6],flush=True)
        np.save(dump,trajs)
        np.save('keep.npy',mask)
    return reason
mv.validate_generated_motion=check
runpy.run_path(str(r/'tools/bwm.py'),run_name='__main__')
