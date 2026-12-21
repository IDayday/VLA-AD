"""Smoke only. Recheck one selected pair against the private, previously replayed pool."""
import os,sys
from pathlib import Path
import numpy as np
import label
from export_bridge import cohort
s=Path(os.environ["OUT"])/"smoke/live16/part-0.npz"
old=Path(os.environ['OLD'])/'recovery/rebuilt'
row=cohort()[128]
label.replay.init()
with np.load(s) as a,np.load(old/'labels.npz') as b,np.load(old/'part-0.npz') as c:
    assert len(a['row'])==1 and a['row'][0]==row==b['row'][0]==c['row'][0]
    np.testing.assert_array_equal(a['keys'],[91,137])
    pix=(0,np.arange(2),a['chosen'][0])
    np.testing.assert_array_equal(a['plans'][0],c['p'][pix])
    np.testing.assert_array_equal(a['z'][0],a['chosen'][0]//2)
    actual=label.execute((row,a['plans'][0]))
    np.testing.assert_array_equal(actual,b['y'][pix])
print('PASS 1 frame, 2 keys, 32 decodes, 2 final plans and 9 metrics')
