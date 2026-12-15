"""Pause only the verified task ranks, immediately after each active camera commits."""
import argparse,os,sys,json,time,signal,hashlib
from pathlib import Path
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import read,atomic,process_identity
TASK=Path(__file__).resolve().parents[2]
def pgrp(pid):
    return int((Path('/proc')/str(pid)/'stat').read_text().split(') ',1)[1].split()[2])
def marker(pid):
    fields=(Path('/proc')/str(pid)/'environ').read_bytes().split(b'\0')
    return dict(v.split(b'=',1) for v in fields if b'=' in v).get(b'COMPUTE_POOL_TASK',b'').decode()
def running(pid):
    p=Path('/proc')/str(pid)/'stat'
    try:return p.exists() and p.read_text().split(') ',1)[1].split()[0]!='Z'
    except OSError:return False
def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args()
    pool=Path('/mnt/workspace/compute-pool/pools/main')
    claim=pool/'claims'/a.task
    start=read(claim/'STARTED.json');owner=read(claim/'OWNER.json')
    here=process_identity(os.getpid())
    for field in ['boot','pid_namespace']:
        if here[field]!=start['node_identity'][field]:raise ValueError('Different node identity')
    lead=process_identity(start['identity']['pid'])
    if lead!=start['identity']:raise ValueError('Task leader identity differs')
    group=start['pgid'];ranks=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        pid=int(proc.name)
        try:
            argv=[x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
            entry=next((x for x in ['code/render_shard.py','code/phase3/resume_rank.py'] if x in argv),None)
            if entry is None:continue
            k=argv.index(entry);manifest=Path(argv[k+1])
            if manifest.parent!=a.run or not manifest.name.startswith('rank-'):continue
            if pgrp(pid)!=group or marker(pid)!=a.task:raise ValueError('Task marker does not match')
            log=manifest.with_suffix('.log')
            text=log.read_text(errors='replace')
            starts=[l.split(' ',1)[1] for l in text.splitlines() if l.startswith('START ')]
            if not starts:raise ValueError('No current camera in '+log.name)
            target=starts[-1]
            episodes=[json.loads(line) for line in manifest.read_text().splitlines()]
            episode=next(e for e in episodes if e['sample_id']==target.split('--')[0])
            camera_root=Path(episode.get('resume_run',a.run))/'rendered'
            ranks.append(dict(pid=pid,identity=process_identity(pid),rank=manifest.stem,target=target,log=str(log),camera_root=str(camera_root)))
        except (OSError,ProcessLookupError):continue
    if len(ranks)!=16:raise ValueError('Expected sixteen task-owned rank processes, got '+str(len(ranks)))
    dest=a.run/'pause'
    dest.mkdir(exist_ok=True)
    record=dict(task=a.task,node=owner['node'],pgid=group,requested=time.time(),ranks=ranks,stopped=[],status='WAITING_CAMERA_BOUNDARY')
    atomic(dest/'state.json',record)
    pending=list(ranks);deadline=time.monotonic()+1080
    while pending:
        for r in list(pending):
            pid=r['pid'];proof=Path(r['camera_root'])/(r['target']+'.json')
            forced=time.monotonic()>=deadline
            if not running(pid):
                record['stopped'].append(dict(r,already_exited=True));pending.remove(r);continue
            if not proof.is_file() and not forced:continue
            if process_identity(pid)!=r['identity'] or marker(pid)!=a.task or pgrp(pid)!=group:
                raise ValueError('Process identity changed before stopping')
            if proof.exists():
                data=read(proof)
                if data['sample_id']!=r['target'] or data['steps']!=30 or data['seed']!=1212:raise ValueError('Different camera proof')
                frames=Path(r['camera_root'])/r['target']
                if not all((frames/f'{i:02d}.png').is_file() for i in range(57)):raise ValueError('Incomplete camera frames')
            os.kill(pid,signal.SIGTERM)
            record['stopped'].append(dict(r,at=time.time(),camera_committed=proof.is_file(),forced=forced))
            pending.remove(r)
            atomic(dest/'state.json',record)
            print('RANK_PAUSED',r['rank'],r['target'],proof.is_file(),flush=True)
        if pending:time.sleep(.25)
    def members():
        result=[]
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():continue
            try:
                pid=int(proc.name)
                if pgrp(pid)==group and running(pid):result.append(pid)
            except OSError:pass
        return result
    end=time.monotonic()+90
    while members() and time.monotonic()<end:time.sleep(2)
    left=members()
    if left:
        for pid in left:
            if marker(pid)!=a.task:raise ValueError('Unexpected process in owned group')
            os.kill(pid,signal.SIGTERM)
        time.sleep(10)
    left=members()
    if left:raise ValueError('Task group still active '+str(left))
    record.update(status='PAUSED_GROUP_EMPTY',finished=time.time(),remaining_processes=[])
    atomic(dest/'state.json',record)
    print('PAUSED_GROUP_EMPTY',a.task,len(record['stopped']),flush=True)
if __name__=='__main__':main()

