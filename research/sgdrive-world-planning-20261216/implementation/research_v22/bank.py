import torch,numpy as np,json,time
from pathlib import Path
Z=Path(__file__).resolve().parent;D=Z.parent;W=D/'references/w4s_assets'
if (Z/'bank.json').exists():raise SystemExit
a=torch.load(W/'realized_future_emb_navtrain_f7_camf0.pt',weights_only=True,map_location='cpu')
t=[json.loads(s)['token'] for s in open(D/'research_v2/train.jsonl')]
assert len(t)==len(a)==103288 and set(t)==set(a)
h=torch.stack([a[k] for k in t]).float();assert h.shape==(103288,384) and h.isfinite().all() and (h.norm(dim=1)>0).all()
np.save(Z/'future.npy',h.numpy())
(Z/'bank.json').write_text(json.dumps(dict(token_exact=True,scenes=len(t),source=str(W/'realized_future_emb_navtrain_f7_camf0.pt'),time=time.time(),training_only=True)))
try:
 c=torch.load(W/'w4s_navsim_ep23.ckpt',map_location='cpu',weights_only=True)
 print('checkpoint',list(c)[:6],len(c.get('state_dict',c)))
except Exception as e:print('checkpoint not imported',str(e)[-600:])
