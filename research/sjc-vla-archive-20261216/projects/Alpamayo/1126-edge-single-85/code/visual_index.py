"""Index frozen per-image features into one mapped table for single-trajectory offline replay."""
import argparse
from pathlib import Path
import sys
import numpy as np
from checkpoint import TASK,read,save,digest
FIT=TASK/'fits/f003-vision'
sys.path[:0]=[str(FIT),str(TASK/'checkpoints/v009-original-large/policy')]
from visual_head import project,projection
def prepare(stage):
    root=TASK/'work/f003-vision'/stage;rc=read(root/'ACCEPTED.json')
    assert rc['status']=='accepted' and rc['source']==digest(FIT/'front_features.py')
    dest=root.parent/(stage+'-projected');dest.mkdir(exist_ok=True)
    if (dest/'ACCEPTED.json').exists():
        assert read(dest/'ACCEPTED.json')['source']==digest(root/'ACCEPTED.json')
        return
    tokens=[];basis=projection()
    tmp=dest/'array.partial.npy'
    arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(rc['rows'],576))
    for path,sha in sorted(rc['shards'].items()):
        f=root/path;assert digest(f)==sha
        with np.load(f,allow_pickle=False) as u:
            batch=u['tokens'].tolist();data=project(u['image'],basis)
        start=len(tokens);tokens.extend(batch);arr[start:len(tokens)]=data
    assert len(tokens)==rc['rows']==len(set(tokens))
    arr.flush();del arr;tmp.replace(dest/'array.npy')
    save(dest/'tokens.json',tokens)
    save(dest/'ACCEPTED.json',dict(status='accepted',rows=len(tokens),source=digest(root/'ACCEPTED.json'),
         tokens=digest(dest/'tokens.json'),features=digest(dest/'array.npy'),basis_shape=list(basis.shape)))
if __name__=='__main__':prepare(sys.argv[1])
