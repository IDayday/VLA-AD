import os,sys,ast,types,typing,collections
from pathlib import Path
import torch,omegaconf
D=Path(os.environ['SGROOT'])
def read_ckpt(stage):
 from omegaconf import DictConfig,ListConfig
 from omegaconf.nodes import AnyNode
 from omegaconf.base import ContainerMetadata,Metadata
 p=D/'weights'/{'il':'stage2_h20_171.ckpt','rl':'stage3_rl.ckpt'}[stage]
 with torch.serialization.safe_globals([AnyNode,ListConfig,DictConfig,Metadata,ContainerMetadata,type('Any',(),{'__module__':'typing'}),list,int,dict,collections.defaultdict]):
  z=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
 return z
def classes():
 # Use only the exact formatter the official backbone imports from the unrelated lmdeploy agent.
 name='navsim.agents.intervl_agent_wm'
 p=D/'release/navsim/agents/intervl_agent_wm.py'
 f,=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='format_number']
 mod=types.ModuleType(name);exec(compile(ast.Module([f],type_ignores=[]),str(p),'exec'),vars(mod));sys.modules[name]=mod
 from navsim.agents.sgdrive.sgdrive_agent import SGDriveAgent,SGDriveFeatureBuilder
 return SGDriveAgent,SGDriveFeatureBuilder
if __name__=='__main__':
 for s in ['il','rl']:
  d=read_ckpt(s);w=d['state_dict'];print(s,d.keys(),len(w),list(w)[:5],list(w)[-4:]);print([(k,v.shape) for k,v in w.items() if 'ego_status' in k][:4])
 print(classes())
