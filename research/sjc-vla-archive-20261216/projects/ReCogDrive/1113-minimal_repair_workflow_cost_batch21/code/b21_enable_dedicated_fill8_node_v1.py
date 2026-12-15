"""Run in the dedicated eight-card node's console, not in DSW or a queue task."""
from b21_common_v1 import *
import socket,signal,subprocess

JOB='dlcsll4i3gopzrpb';NODE=JOB+'-master-0';BASE=ROOT/'infrastructure/dedicated_fill8_v1'


def alive(pid,script):
    folder=Path('/proc')/str(pid)
    try:
        values=(folder/'stat').read_text().rpartition(')')[2].split()
        if values[0]=='Z':return False
        args=(folder/'cmdline').read_bytes().decode().split('\0')
        return any(v.endswith(script) for v in args if v)
    except OSError:return False


def main():
    assert socket.gethostname()==NODE,'Only the explicitly dedicated eight-card node may run this command'
    previous=BASE/'KEEPER_LAUNCH.json'
    if previous.exists():
        old=read(previous)
        if alive(old['pid'],'/launch-worker'):
            print('Dedicated fill keeper already running:',old['pid'],flush=True);return
    mainpool=Path('/mnt/workspace/compute-pool/pools/main');folder=mainpool/'nodes'/NODE
    hello,live=read(folder/'HELLO.json'),read(folder/'LIVE.json')
    assert hello['instance_id']==live['instance_id']==JOB and len(hello['devices'])==8
    assert not live.get('tasks') and not live.get('unresolved')
    assert not (mainpool/'bindings'/(NODE+'.json')).exists(),'Do not change any already-bound main-pool node'
    pid=hello['identity']['pid'];proc=Path('/proc')/str(pid)
    if proc.exists() and alive(pid,'/pool.py'):
        values=(proc/'stat').read_text().rpartition(')')[2].split()
        assert values[19]==hello['identity']['start_ticks']
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==hello['identity']['boot']
        os.kill(pid,signal.SIGTERM)
        for _ in range(100):
            if not alive(pid,'/pool.py'):break
            time.sleep(.2)
        assert not alive(pid,'/pool.py'),'Previous unbound worker has not exited; no force kill performed'
    # This starts a node resident from an interactive bootstrap command. The
    # filler itself is subsequently submitted and owned by the public facility.
    argv=['/mnt/workspace/compute-pool/bin/launch-worker','--pool',str(BASE/'pool'),'worker',
        '--python',hello['python'],'--gpu-groups','[[0,1,2,3,4,5,6,7]]','--label','dedicated_fill8=1']
    log=(BASE/'worker_keeper.log').open('ab')
    child=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(BASE/'KEEPER_LAUNCH.json',dict(status='STARTED_ONLY_USER_DEDICATED_EIGHT_CARD_NODE_KEEPER',time=stamp(),pid=child.pid,
        job=JOB,node=NODE,argv=argv,main_pool_not_modified=True,private_pool=str(BASE/'pool'),no_other_node_restarted=True),replace=True)
    print('Dedicated fill keeper launched:',child.pid,'; DSW will verify and bind it.',flush=True)


if __name__=='__main__':main()
