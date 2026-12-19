"""Re-screen the unfiltered frozen coarse bank with exactly the new behavioral checks."""
import planner19 as pl
import test19 as run
import numpy as np
import sys
from collections import defaultdict
def prior(x,r):
    ctx=pl.reasons(x)
    src=dict(row=x.r['i'],kind='covered',o='',name='')
    raw=pl.raw_seeds(x,src)
    grid=pl.lattice(x,ctx,src,raw)
    grid.sort(key=lambda q:0 if q[0]==84 else 1)
    p,t,_=pl.unpack(raw+grid,x)
    return p,[str(int(a))for a in t]
# All compared trajectories undergo the same batched V2 checks; parity audit one valid witness per source per mode.
if __name__=='__main__':
    pl.proposals=prior
    run.run('hold','prior3',0,6)
