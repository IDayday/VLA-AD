"""Process-private socket, no network listener or shared filesystem RPC."""
from multiprocessing.connection import Connection
from pathlib import Path
import importlib.util,os,socket,subprocess,sys,time
HERE=Path(__file__).resolve().parent
class Client:
    def __init__(self,cmd,*params,device=None):
        a,b=socket.socketpair()
        env=os.environ.copy()
        if device is not None:
            env.update(CUDA_VISIBLE_DEVICES=str(device),WE_CARD=str(device))
        self.proc=subprocess.Popen([*cmd,str(b.fileno()),*map(str,params)],pass_fds=[b.fileno()],env=env)
        b.close()
        self.conn=Connection(a.detach())
    def rx(self):
        if not self.conn.poll(480):raise TimeoutError('local worker')
        return self.conn.recv()
    def call(self,*req):
        self.conn.send(req)
        return self.rx()
    def close(self):
        self.conn.close()
        if self.proc.wait(timeout=90):raise RuntimeError('local worker failed')
def driver(model,seed,script=HERE/'ga_driver.py',python=HERE/'ga',device=None):
    return Client([python,Path(__file__).resolve()],script,model,seed,device=device)
if __name__=='__main__':
    fd,script,model,seed=sys.argv[1:]
    sock=Connection(int(fd))
    start=time.monotonic()
    spec=importlib.util.spec_from_file_location('external_driver',script)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    if os.environ.get('WE_CARD') is not None:
        import torch
        if torch.cuda.device_count()!=1 or os.environ['CUDA_VISIBLE_DEVICES']!=os.environ['WE_CARD']:raise ValueError('bad driver mask')
        print('Driver binding',os.environ['WE_CARD'],torch.cuda.get_device_properties(0).uuid,flush=True)
    actor=mod.Driver(model,int(seed))
    print('Driver ready',actor.info,time.monotonic()-start,flush=True)
    sock.send((actor.cameras,actor.info))
    history={}
    while True:
        try:method,sid,*args=sock.recv()
        except EOFError:break
        if method=='plan':
            history[sid]=(history.get(sid,[])+args[0])[-4:]
            if len(history[sid])!=4:raise ValueError('driver history')
            args=[history[sid]]
        elif method=='reset':
            history.pop(sid,None)
        sock.send(getattr(actor,method)(sid,*args))
