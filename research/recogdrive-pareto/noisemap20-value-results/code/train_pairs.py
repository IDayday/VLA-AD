"""Use the original trainer, including data, checkpoint and schedule integrity checks."""
import sys,json
from stats20 import ROOT,sha
import train_g as train
from pathlib import Path
import numpy as np
arm=sys.argv[1]
assert arm in ('repair','refresh','matched','G3a','G3b','G4a','G4b')
report=json.loads((ROOT/'dose.json').read_text())
folder=ROOT/'branches'
ref=json.loads((folder/'table.json').read_text())
assert report['arms'][arm]['target_hash']==ref['fingerprints'][arm]
assert ref['shape']==[10,85109]
if arm.startswith('G'):assert report['pairs'][arm[:2]]['different']>0
with np.load(folder/'targets.npz') as d:
    assert d[arm].shape==d['z'].shape==(10,85109)
    assert d['rows'].shape==(85109,)
    for k in ['z','rows',arm]:assert train.digest(d[k])==ref['fingerprints'][k]
print('branch entry',arm,sha(Path(__file__)),flush=True)
from resume_g import resume
resume(arm)
