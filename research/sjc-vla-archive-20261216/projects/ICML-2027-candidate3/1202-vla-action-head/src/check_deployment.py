"""Compare frozen prediction entry points to their development outputs on identical observations."""
from pathlib import Path
import json
import numpy as np
import torch
from copy import deepcopy
from deploy_policy import FrozenPolicy,ROOT
from pack_labels import atomic_json

folder=ROOT/'configs/selection';specs=json.loads((folder/'first-development.json').read_text())
panel=json.loads((ROOT/'evidence/native/tune-panels/dev.json').read_text())['tokens'][:16]
corpus=ROOT/'cache/corpus-v1/TUNE';source=np.load(corpus/'tokens.npy');lookup={t:i for i,t in enumerate(source)}
rows=[lookup[t] for t in panel];prefix=torch.from_numpy(np.load(corpus/'prefix.npy',mmap_mode='r')[rows]).to('cuda');aux=torch.from_numpy(np.load(corpus/'aux.npy')[rows]).to('cuda')
checks=[]
for selection in specs['selection']:
    name=selection['name'];solo=next(s for s in specs['policies'] if s['name']==name+'-s1202')
    model=FrozenPolicy(solo,'cuda');ids,_=model.decide(prefix,aux);selected=ids.cpu().numpy()
    dev=ROOT/'runs/dev-v1'/(selection['family']+'-s1202')/(selection['mode']+'.npz')
    with np.load(dev) as saved:
        assign={t:i for i,t in enumerate(saved['token'])};ref=saved['action_id'][[assign[t] for t in panel]]
    if not np.array_equal(selected,ref):raise ValueError(f'Deployment differs for {name}: {selected} vs {ref}')
    duplicate=deepcopy(solo);duplicate['members']*=2;double=FrozenPolicy(duplicate,'cuda');did,_=double.decide(prefix,aux)
    if not np.array_equal(did.cpu().numpy(),selected):raise ValueError(f'Duplicating identical members changed {name}')
    checks.append({'name':name,'rows':len(panel),'exact_solo':True,'exact_duplicated':True})
    del double,model;torch.cuda.empty_cache()
atomic_json(ROOT/'evidence/deployment-dsw.json',{'status':'PASS','checks':checks,'tokens':panel})
