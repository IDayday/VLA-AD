from dr_common import *
setup('dsw_smoke',1,True)
import torch,numpy as np,importlib.metadata as md
from dr_model import load,encoded,fresh_features
torch.set_num_threads(1);torch.manual_seed(20261028);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert read(ROOT/'manifests/OFFICIAL_COPY.json')['status']=='PASS_OFFICIAL_SOURCE_AND_ASSET_COPY'
model,cfg,audit=load();item=read(B8/'mixed17/manifests/CACHE_INDEX.json')['chunks'][0]
with np.load(item['array']['path']) as z:i=int(z['indices'][0]);oldx=z['scene_features'][0];olde=z['ego_token'][0]
features={k:v[None].cuda() for k,v in fresh_features(i,cfg).items()};got={}
def hookx(m,a,v):got['x']=v
def hooke(m,a,v):got['e']=v[:,None]
hx=model.image_backbone.register_forward_hook(hookx);he=model.hist_encoding.register_forward_hook(hooke)
with torch.inference_mode():
 native=model(features);hx.remove();he.remove();plans,proxy,logits=encoded(model,got['e'],got['x'])
 assert torch.equal(plans,native['proposals']) and torch.equal(proxy,native['pdm_score'])
 x=torch.tensor(oldx[None],device='cuda');e=torch.tensor(olde[None],device='cuda');cached,qp,_=encoded(model,e,x)
 errors=dict(scene=float((x-got['x']).abs().max()),ego=float((e-got['e']).abs().max()),plans=float((cached-plans).abs().max()),proxy=float((qp-proxy).abs().max()))
 assert max(errors.values())<1e-4,errors;assert int(qp.argmax(-1))==int(proxy.argmax(-1))
 selected=int(proxy.argmax(-1));p=plans[0].cpu().numpy();q=proxy[0].cpu().numpy();ll=logits[0].cpu().numpy()
save_npz(ROOT/'selftest/v2/DSW_PREDICTIONS.npz',indices=np.array([i]),plans=p[None],proxy=q[None],logits=ll[None])
from dr_score_v2 import init,score_case
init();row=read(B8/'manifests/ORDINARY.json')['rows'][i];v=score_case((i,p,row,True));save_npz(ROOT/'selftest/v2/DSW_TRUE.npz',components=v['components'])
atomic(ROOT/'selftest/v2/DSW_COMPLETE.json',dict(status='PASS_DR1_DSW_COMPLETE_CHAIN',time=stamp(),index=i,selected=selected,selected_PDMS=float(v['components'][selected,0]*100),oracle_PDMS=float(v['components'][:,0].max()*100),cached_vs_fresh_errors=errors,full_official_forward_exact=True,all64_independent_native_score_error=v['exact_error'],score_seconds=v['seconds'],load_audit=audit,packages={k:md.version(k) for k in ['torch','torchvision','timm','numpy','pytorch-lightning','hydra-core']},no_dependencies_installed=True),True)
print('DSW_PASS',errors,v['seconds'],flush=True)
