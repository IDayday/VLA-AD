"""Join front and side current-image embeddings by token, with complete source coverage."""
import sys
import numpy as np
from checkpoint import TASK,read,save,digest
def prepare(stage):
    front=TASK/'work/f003-vision'/(stage+'-projected');side=TASK/'work/f007-sides'/stage
    fr=read(front/'ACCEPTED.json');sr=read(side/'ACCEPTED.json')
    assert fr['status']==sr['status']=='accepted' and fr['rows']==sr['rows']
    assert digest(front/'tokens.json')==fr['tokens'] and digest(front/'array.npy')==fr['features']
    tokens=read(front/'tokens.json');index={t:i for i,t in enumerate(tokens)}
    fdata=np.load(front/'array.npy',mmap_mode='r');assert fdata.shape==(len(tokens),576)
    out=side.parent/(stage+'-projected');out.mkdir(exist_ok=True)
    if (out/'ACCEPTED.json').exists():
        old=read(out/'ACCEPTED.json');assert old['front']==digest(front/'ACCEPTED.json') and old['side']==digest(side/'ACCEPTED.json');return
    tmp=out/'array.partial.npy';features=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(tokens),1344))
    features[:,:576]=fdata;seen=set()
    for path,sha in sr['shards'].items():
        p=side/path;assert digest(p)==sha
        with np.load(p,allow_pickle=False) as data:
            names=data['tokens'].tolist();a=data['image']
            assert not seen.intersection(names) and a.shape==(len(names),768);seen.update(names)
            features[[index[n] for n in names],576:]=a
    assert seen==set(tokens);features.flush();del features;tmp.replace(out/'array.npy');save(out/'tokens.json',tokens)
    save(out/'ACCEPTED.json',dict(status='accepted',rows=len(tokens),features=digest(out/'array.npy'),
          tokens=digest(out/'tokens.json'),front=digest(front/'ACCEPTED.json'),side=digest(side/'ACCEPTED.json')))
if __name__=='__main__':prepare(sys.argv[1])
