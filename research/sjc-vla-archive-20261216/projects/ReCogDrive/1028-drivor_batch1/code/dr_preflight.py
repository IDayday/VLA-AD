from dr_common import *
import socket,importlib.metadata as md
setup('preflight/'+socket.gethostname())
import torch
pod=socket.gethostname();assert pod in read(B7/'resources/EXCLUDED_NODES.json')['allowed_pods']
cards=[]
for i in range(torch.cuda.device_count()):
 free,total=torch.cuda.mem_get_info(i);cards.append(dict(index=i,name=torch.cuda.get_device_name(i),free_bytes=free,total_bytes=total))
assert cards and all(c['free_bytes']>70*2**30 for c in cards)
packages={k:md.version(k) for k in ['torch','torchvision','timm','pytorch-lightning','numpy','hydra-core']}
atomic(ROOT/'resources/preflight'/pod/'COMPLETE.json',dict(status='PASS_DR1_NODE_PREFLIGHT',time=stamp(),pod=pod,python=sys.executable,cards=cards,packages=packages,cpu_affinity=len(os.sched_getaffinity(0)),memory=Path('/proc/meminfo').read_text().splitlines()[:4],mounts={str(p):p.is_dir() for p in [WORK,Path('/mnt/data'),Path('/mnt/yehr_workspace')]}),True)
print('PASS',pod,len(cards),flush=True)
