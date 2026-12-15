"""Explicit user stop: only the identity-checked task process group, never worker/node."""
from b22_common_v1 import *
import argparse,signal
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def members(group):
    out=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            raw=(p/'stat').read_text();f=raw[raw.rfind(')')+2:].split()
            if int(f[2])==group and f[0]!='Z':out.append(int(p.name))
        except (FileNotFoundError,ProcessLookupError):pass
    return out

def main(task):
    assert task.startswith('b22_optsft_')
    s=read(POOL/'claims'/task/'STARTED.json');pgid=s['pgid'];expected=s['identity'];node=os.uname().nodename
    assert s['owner']['node']==node and pgid!=os.getpgrp()
    p=Path('/proc')/str(expected['pid']);stopped=[]
    if p.exists():
        stat=(p/'stat').read_text();f=stat[stat.rfind(')')+2:].split()
        assert f[19]==expected['start_ticks'] and int(f[2])==pgid==expected['pid']
        assert os.readlink(p/'ns/pid')==expected['pid_namespace']
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==expected['boot']
        cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()
        assert '/stage3_optimized_sft_v1/code/b22_optsft_' in cmd
        stopped=members(pgid);os.killpg(pgid,signal.SIGTERM)
        limit=time.monotonic()+60
        while members(pgid) and time.monotonic()<limit:time.sleep(.2)
        assert not members(pgid),('owned_SFT_processes_still_alive',members(pgid))
    root=ROOT/'stage3_optimized_sft_v1';assets=[]
    for group in ['B22-OPT-SFT-NAT','B22-OPT-SFT-BAL']:
        g=root/'runs'/group
        if not g.exists():continue
        for latest in g.glob('*/*/LATEST.json'):
            d=read(latest);assert Path(d['weights']['path']).exists()
            assets.append(dict(group=group,latest=ref(latest),update=d['completed_updates'],weights=d['weights'],
                source_checkpoint_not_deleted=True))
    save(root/'resources/SFT_STOP_ACK_V1.json',dict(status='USER_SFT_STOP_CONFIRMED_OWN_PROCESS_GROUP_EXITED',time=stamp(),
        task=task,node=node,process_group=pgid,stopped_PIDs=stopped,existing_checkpoints=assets,
        worker_node_and_other_tasks_not_stopped=True,no_new_checkpoint_wait_requested=True,
        no_uncommitted_updates_claimed_saved=True))
    print('OWN_SFT_TASK_STOPPED',task,len(stopped),'CHECKPOINTS_RETAINED',len(assets),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);main(p.parse_args().task)
