"""Publish a node-local admission marker for unchanged public-worker routing."""
import argparse,os,socket,sys
from pathlib import Path
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import read,atomic,process_identity,stamp
def main():
    p=argparse.ArgumentParser();p.add_argument('job');p.add_argument('output',type=Path);a=p.parse_args()
    node=a.job+'-master-0';pool=Path('/mnt/workspace/compute-pool/pools/main')
    hello=read(pool/'nodes'/node/'HELLO.json');binding=read(pool/'bindings'/(node+'.json'));here=process_identity(os.getpid())
    if socket.gethostname()!=node or hello['instance_id']!=a.job or binding['status']!='BOUND':raise ValueError('Wrong or unbound node')
    if any(here[k]!=hello['identity'][k] for k in ['boot','pid_namespace']):raise ValueError('Different node identity')
    if len(hello['devices'])!=16 or hello['cpu_count']<81 or hello['memory_gb']<1025:raise ValueError('Insufficient hardware')
    marker=Path('/dev/shm')/('wm2-p3-window-20261214-'+a.job)
    receipt=dict(job=a.job,node=node,marker=str(marker),boot=here['boot'],time=stamp())
    atomic(marker,receipt);atomic(a.output,receipt);print('ADMITTED',a.job,str(marker),flush=True)
if __name__=='__main__':main()
