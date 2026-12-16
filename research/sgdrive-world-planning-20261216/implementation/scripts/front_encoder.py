"""F0-only prefill for new observations. No access to scene identities or scored labels."""
from pathlib import Path
import os,json,socket,sys,torch
from torch.nn import functional as F
import numpy as np
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D.parents[1]/'tools/qwen_drive_64'))
from alpamayo_prefix import FrozenAlpamayoPrefix
@torch.inference_mode()
def encode(m,frames,times):
 from alpamayo2_edge.chat_template import build_conversation
 from alpamayo2_edge.helper import _tokenize_messages,to_device
 assert len(frames)==len(times)==4
 z=dict(image_frames=[torch.from_numpy(a.copy()).permute(2,0,1).contiguous() for a in frames],camera_indices=torch.ones(4,dtype=torch.long),absolute_timestamps=torch.tensor(times,dtype=torch.long),camera_pixel_bounds={1:(163840,196608)},nav_text=[''])
 msgs=build_conversation(z,num_tokens_per_history_traj=0,include_camera_ids=True,system_prompt=getattr(m.config,'system_prompt',None))
 d=to_device(_tokenize_messages(msgs,m.processor,include_closed_thinking=True),m.device,torch.bfloat16)
 h=m.vlm.model(**d,use_cache=False).last_hidden_state[0];m.projected=None
 loc=torch.where(d['input_ids'][0]==m.config.vlm_config.image_token_id)[0]
 off=0;values=[];r=m.config.vlm_config.vision_config.spatial_merge_size
 for j,(nt,height,width) in enumerate(d['image_grid_thw'].tolist()):
  assert nt==1
  a=height//r;b=width//r;side=8 if j==3 else 4
  img=h[loc[off:off+a*b]].T.reshape(1,2048,a,b).float()
  p=F.adaptive_avg_pool2d(img,(side,side))[0].permute(1,2,0).bfloat16().cpu()
  v=p.float().reshape(side//2,2,side//2,2,2048).mean((1,3)).flatten(0,1)
  values.append(v);off+=a*b
 out=torch.cat(values).bfloat16()
 assert off==len(loc) and out.shape==(28,2048) and out.isfinite().all()
 return out.view(torch.uint16).numpy().tobytes()
if __name__=='__main__':
 torch.cuda.set_device(0)
 with socket.socket(fileno=int(sys.argv[1])) as sock,sock.makefile('rb') as f:
  m=FrozenAlpamayoPrefix();sock.sendall(b'READY\n')
  for line in f:
   q=json.loads(line)
   frames=[np.frombuffer(f.read(int(np.prod(shape))),dtype=np.uint8).reshape(shape) for shape in q['shapes']]
   sock.sendall(encode(m,frames,q['times']))
