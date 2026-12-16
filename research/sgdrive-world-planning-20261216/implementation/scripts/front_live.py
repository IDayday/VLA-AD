from edge_fusion import D,Z,ARMS,Net,expand,utility,torch,np,json,os
import subprocess,socket,atexit,sys
class Live:
 def __init__(self):
  server,child=socket.socketpair()
  runtime=D.parent/'qwen_drive_64_wta_20261128/runtime/alpamayo2_edge_python'
  env=dict(os.environ,PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
  self.proc=subprocess.Popen([str(runtime),'-B','-u',str(D/'scripts/front_encoder.py'),str(child.fileno())],env=env,stdin=subprocess.DEVNULL,stdout=sys.stderr,pass_fds=(child.fileno(),))
  child.close();server.settimeout(450);self.sock=server;self.f=server.makefile('rb')
  atexit.register(self.close)
  with torch.random.fork_rng(devices=[]):
   m=Net();a=torch.load(Z/'heads.pt',map_location='cpu',weights_only=True)
   assert a['config']['variants']==ARMS and ARMS[1]=='front'
   m.load_state_dict({k[7:]:v for k,v in a['state'].items() if k.startswith('nets.1.')},strict=True)
   self.net=m.cuda().eval()
  assert self.f.readline()==b'READY\n'
 def close(self):
  if self.sock.fileno()==-1:return
  self.f.close();self.sock.close()
  try:self.proc.wait(20)
  except subprocess.TimeoutExpired:self.proc.terminate();self.proc.wait(15)
 def send(self,images,times):
  assert len(images)==4 and all(x.dtype==np.uint8 and x.shape[-1]==3 for x in images)
  self.sock.sendall((json.dumps(dict(shapes=[x.shape for x in images],times=times))+'\n').encode())
  for x in images:self.sock.sendall(x.tobytes())
 def get(self):
  data=self.f.read(28*2048*2)
  return torch.frombuffer(bytearray(data),dtype=torch.bfloat16).reshape(1,28,2048)
 @torch.inference_mode()
 def choose(self,a,e,raw):
  p=expand(raw.cpu().float()).to(raw.device)
  h=self.net.scene(a[:,:0],a.to(raw.device),'front')[1]
  scores=utility(self.net.decode(h,e,p))
  assert torch.isfinite(scores).all()
  return p[torch.arange(len(p),device=p.device),scores.argmax(1)],scores
