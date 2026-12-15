from b13_common import *
def main():
 environment('preflight/'+os.getenv('HOSTNAME','DSW'));check_code();import torch,numpy as np
 assert torch.cuda.is_available();devices=[]
 for j in range(torch.cuda.device_count()):
  x=torch.tensor([1.,2.],device=f'cuda:{j}');assert float(x.sum())==3.;torch.cuda.synchronize(j)
  devices.append(dict(device=j,name=torch.cuda.get_device_name(j),memory=torch.cuda.get_device_properties(j).total_memory))
 for p in [W,Path('/mnt/data'),Path('/mnt/yehr_workspace')]:assert p.is_dir()
 atomic(ROOT/'resources/preflight'/os.getenv('HOSTNAME','DSW')/'COMPLETE.json',dict(status='PASS_B13_PREFLIGHT',time=stamp(),devices=devices,CPU=os.cpu_count(),affinity=len(os.sched_getaffinity(0)),memory=Path('/proc/meminfo').read_text().splitlines()[:4],torch=torch.__version__,numpy=np.__version__),True)
 print('B13_PREFLIGHT_PASS',devices,flush=True)
if __name__=='__main__':main()
