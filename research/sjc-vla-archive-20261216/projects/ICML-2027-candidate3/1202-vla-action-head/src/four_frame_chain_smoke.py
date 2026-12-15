"""Check the three-transition cold-start certificate on four truly consecutive original requests."""
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from pack_labels import atomic_json
from residual_panel import read,sha
import four_frame_emissions as emit
import four_frame_replay as replay

ROOT=emit.ROOT
source=emit.rows('TUNE-dev')
take=None
for i in range(len(source)-3):
    seq=source[i:i+4]
    if len({r['raw_path'] for r in seq})==1 and [r['frame_index'] for r in seq]==list(range(seq[0]['frame_index'],seq[0]['frame_index']+4)):
        take=seq;break
if take is None:raise ValueError('No genuine four-request chain')
base=ROOT/'cache/four-frame-chain-smoke'
folder=base/'fixture';folder.mkdir(parents=True,exist_ok=True)
a=SimpleNamespace(split='TUNE-dev',rank=0,world=1,fixture=True,out=folder)
emit.work(a,take)
f=folder/'rank-00.npz';r=read(f.with_suffix('.json'))
if sha(f)!=r['sha256'] or r['mechanical_duplicate_replays']!=9:raise ValueError('Exact raw-snapshot emissions did not recur')
with np.load(f) as z:np.savez_compressed(folder/'emissions.npz',**{k:z[k] for k in z.files})
atomic_json(folder/'PASS.json',{'status':'PASS','scope':'TUNE-dev','rows':4,'world':1,'digest':sha(folder/'emissions.npz'),
 'published_outcome_access':False,'original_full_indices':list(range(i,i+4))})
replay.BASE=base;replay.rows=lambda scope:take
replay.main(SimpleNamespace(scope='TUNE-dev',fixture=True,workers=2))
s=read(folder/'predictions/PASS.json')
if s['three_edge_online_checks'][0]!=1 or s['identical_cross_request_snapshot_emissions']!=3:raise ValueError('Missing strictly observable three-transition check')
print('chain validated',s['three_edge_online_checks'],flush=True)
