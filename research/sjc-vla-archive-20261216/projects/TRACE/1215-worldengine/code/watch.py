"""Supervise active local transfer, extraction and authorized pool conversions. No automatic publication."""
import time,datetime,fcntl,os,json,sys,shutil,errno
from pathlib import Path
from catalog import ROOT,write
from fetch import rows
from budget import train,ceiling
from report import generate
os.chdir(ROOT)
def locked(name):
    with open('work/'+name+'.lock','a+') as fd:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
def monitor():
    guard=open('work/watch.lock','a+')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    before=None;refresh=0
    while True:
        try:
            completed={s.stem for s in Path('receipts/downloads').glob('*.json')}
            extracted={s.stem for s in Path('receipts/extracted').glob('*.json')}
            converted={s.stem for s in Path('receipts/scenes').glob('*.json')}
            pending=len(rows)-len(completed);unpacked=len(rows)-len(extracted)
            outstanding=144-len(converted)
            local=[(k,locked(k)) for k in ['fetch','unpack','ingest']]
            flags=[x.name for x in Path('receipts/faults').glob('*.json')]
            if pending and not local[0][1]:flags.append('fetch offline')
            if unpacked and not local[1][1]:flags.append('unpack offline')
            if outstanding and not local[2][1]:flags.append('ingest offline')
            recent=time.time()-Path('logs/fetch.log').stat().st_mtime
            if pending and recent>900:flags.append('transfer idle > 15 min')
            if len(completed-extracted)>4 or (completed-extracted and max(time.time()-Path(f'receipts/downloads/{sha}.json').stat().st_mtime for sha in completed-extracted)>3000):
                flags.append('check extraction backlog')
            expected={r['sha256'] for r in rows if r['sha256'] in extracted and '/assets/part' in r['path'] and 'navtest_failures' not in r['path']}
            if expected-converted and max(time.time()-Path(f'receipts/extracted/{sha}.json').stat().st_mtime for sha in expected-converted)>2700:
                flags.append('check conversion backlog')
            if pending:
                import psutil
                try:
                    pid=int(Path('work/fetch.pid').read_text())
                    proc=psutil.Process(pid)
                    if Path(proc.cwd())!=ROOT:flags.append('process identity changed')
                    rates=[]
                    for child in proc.children():
                        try:
                            cmd=child.cmdline()
                            if not cmd:continue
                            if child.name()=='curl':
                                if '--limit-rate' not in cmd:
                                    flags.append('unlimited curl');break
                                rates.append(int(cmd[cmd.index('--limit-rate')+1]))
                        except (psutil.NoSuchProcess,psutil.ZombieProcess):pass
                    training=all(x['sha256'] in completed for x in rows if not train(x))
                    if sum(rates)>ceiling(training):flags.append('rate limit exceeded')
                except psutil.NoSuchProcess:
                    if not locked('fetch'):flags.append('transfer process exited')

            if shutil.disk_usage(ROOT).free<2500*10**9:flags.append('review remaining disk')
            now=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
            result=dict(time=now,verified=len(completed),extracted=len(extracted),converted_parts=len(converted),total=len(rows),
                        complete_bytes=sum(r['size'] for r in rows if r['sha256'] in completed),local=local,attention=flags)
            write('receipts/monitor.json',result)
            state=(pending,unpacked,outstanding)
            if state!=before or time.time()>refresh or flags:
                print(json.dumps(result),flush=True)
                if state!=before:generate()
                before=state
                refresh=time.time()+1200
            if flags:raise SystemExit(2)
            if not any(state):return
            time.sleep(60)
        except OSError as exc:
            if exc.errno not in (errno.ESTALE,errno.EIO,errno.EAGAIN,errno.ETIMEDOUT):raise
            print('Retrying transient I/O',repr(exc),flush=True);time.sleep(30)
if __name__=='__main__':monitor()
