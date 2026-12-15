"""Compare every saved VLM parameter to the release, accounting for the BF16 to FP32 load."""
from collections import Counter
import json
from pathlib import Path
import struct
import sys
import time
import numpy as np

task=Path(__file__).resolve().parents[1]
def index(directory):
    tensors={}
    for f in directory.glob('*.safetensors'):
        with f.open('rb') as s:
            n=struct.unpack('<Q',s.read(8))[0]
            h=json.loads(s.read(n))
        for name,rec in h.items():
            if name!='__metadata__': tensors[name]=(f,n+8+rec['data_offsets'][0],rec['dtype'],rec['shape'])
    return tensors

def verify(group):
    directory=task/'runs'/f'{group}-r2'/'checkpoint-50'
    orig=index(task.parent/'public/models/Alpamayo2-Edge')
    new=index(directory)
    assert new.keys()==orig.keys()
    counts=Counter();changed=Counter()
    for name,(oldfile,offset,dtype,shape) in orig.items():
        f,position,target_dtype,target_shape=new[name]
        assert dtype=='BF16' and target_dtype=='F32' and shape==target_shape
        family=name.split('.')[0];counts[family]+=1
        size=int(np.prod(shape))
        with oldfile.open('rb') as a, f.open('rb') as b:
            a.seek(offset); b.seek(position)
            for start in range(0,size,1<<20):
                count=min(size-start,1<<20)
                native=np.frombuffer(a.read(count*2),dtype='<u2').astype('<u4')<<16
                actual=np.frombuffer(b.read(count*4),dtype='<u4')
                if not np.array_equal(native,actual):
                    changed[family]+=1
                    break
    if changed['vlm'] or not changed['expert']: raise ValueError(changed)
    return dict(group=group,step=50,tensors=dict(counts),changed_tensors={k:changed[k] for k in counts})
if __name__=='__main__':
    for group in sys.argv[1:]:
        if group not in ('g1','g3'): raise ValueError(group)
        p=task/'runs'/f'{group}-r2/checkpoint-50/trainer_state.json'
        while not p.exists(): time.sleep(10)
        result=verify(group)
        (task/'records'/f'{group}-frozen-50.json').write_text(json.dumps(result,indent=2)+'\n')
        print(result,flush=True)
