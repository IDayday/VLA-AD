"""Keep private readouts returned by the unmodified compare function for aggregate diagnostics."""
import os,sys
from pathlib import Path
import numpy as np
def main():
    sys.path.insert(0,os.environ['J'])
    import fit26
    dest=Path(os.environ['OUT'])/'dense'/'private-readouts'
    original=fit26.validation
    def logged(net,arm,ds,*args,**kwargs):
        if arm is None:dest.mkdir(exist_ok=False)
        value,(q,p,y)=original(net,arm,ds,*args,**kwargs)
        with (dest/((arm or 'parent')+'.npz')).open('xb') as stream:
            np.savez(stream,q=q,p=p,y=y,logs=np.unique(ds.logs,return_inverse=True)[1])
        return value,(q,p,y)
    fit26.validation=logged
    fit26.main()
if __name__=='__main__':main()
