"""One-shot extraction of the files already verified when the user paused downloads."""
import fcntl,json,os
from pathlib import Path
from catalog import ROOT,write
from fetch import rows,ok
from unpack import staging,run
from watch import locked
os.chdir(ROOT)
assert Path('work/fetch.pause').is_file() and not locked('fetch')
guard=open('work/unpack.lock','a+')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
chosen=[r for r in rows if ok(r)]
paused=json.load(open('receipts/monitor.json'))
assert len(chosen)==28 and sum(r['size'] for r in chosen)==523229747118
assert paused['verified']==28 and paused['active_downloads']==0
for sp,parts in [('navtest',list(range(1,10))+[15]),('navtrain',[1,129]),('navtest_failures',[1,2,3])]:
    assert sorted(Path(r['path']).name for r in chosen if f'/{sp}/assets/part' in r['path'])==[f'part{i:03d}.tar.gz' for i in parts]
manifest=dict(scope='existing',sources=chosen,source_bytes=sum(r['size'] for r in chosen))
dst=Path('receipts/initial-existing.json')
if dst.exists():assert json.load(dst.open())==manifest
else:write(dst,manifest)
for r in chosen:
    if not Path('receipts/extracted',r['sha256']+'.json').exists():
        print('extract locally',r['path'],flush=True)
        run(r,staging())
print('complete',len(chosen),flush=True)
