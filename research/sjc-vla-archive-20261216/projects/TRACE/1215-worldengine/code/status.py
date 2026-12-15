"""Network progress counts completed files once, plus distinct bytes in progress."""
import datetime,json,os,time
from pathlib import Path
from catalog import ROOT
from budget import train,ceiling

def recent(now,seconds):
    # Whole ranges only. A partial range crossing either edge affects this figure.
    total=0
    with Path('logs/fetch.log').open() as f:
        for line in f:
            r=line.split()
            if len(r)<6 or r[1]!='range':continue
            try:
                ts=datetime.datetime.fromisoformat(r[0]).timestamp()
                if now-seconds<=ts<=now:total+=int(r[4])
            except ValueError: continue
    return total/seconds/1e6

def main():
    os.chdir(ROOT)
    files=json.loads((ROOT/'receipts/selected.json').read_text())
    staged={f.stem for f in (ROOT/'receipts/extracted').glob('*.json')}
    total=sum(f['size'] for f in files)
    # Check receipts after each directory walk so assembly cannot double-count
    # a new completed file and the range files it is currently releasing.
    verified=verified_bytes=parts=0
    groups={k:dict(files=0,received=0,expected=0,verified=0,remaining=0) for k in ('navtrain_assets','other')}
    for spec in files:
        group=groups['navtrain_assets' if train(spec) else 'other']
        group['files']+=1;group['expected']+=spec['size']
        sha=spec['sha256'];chunks={}
        folder=Path('tmp/parts')/sha
        proof=Path('receipts/downloads')/(sha+'.json')
        if not proof.is_file() and folder.is_dir():
            for f in folder.iterdir():
                offset=f.name.removesuffix('.writing')
                if not offset.isnumeric():continue
                try:chunks[offset]=max(chunks.get(offset,0),f.stat().st_size)
                except FileNotFoundError:pass
        if proof.is_file():
            verified+=1;verified_bytes+=spec['size']
            group['verified']+=1;group['received']+=spec['size']
        else:
            part=min(sum(chunks.values()),spec['size'])
            parts+=part;group['received']+=part
        group['remaining']=group['expected']-group['received']
    now=time.time()
    dt=now-datetime.datetime.fromisoformat(Path('logs/fetch.log').open().readline().split()[0]).timestamp()
    training=groups['other']['files']==groups['other']['verified']
    limit=ceiling(training)
    primary=groups['other']['remaining']
    low=groups['navtrain_assets']['remaining']
    changed=json.loads(Path('receipts/rate-change.json').read_text())
    seconds=max(1,min(3600,int(now-changed['at'])))
    sample=json.loads(Path('receipts/rate-check.json').read_text())
    observed=recent(now,seconds)
    remaining=total-parts-verified_bytes
    lower=primary/ceiling(False)+low/ceiling(True)
    estimate=round(lower*max(1,limit/observed/1e6)/3600,2) if observed else (None if remaining else 0)
    primary_eta=round(primary/min(observed*1e6,ceiling(False))/3600,2) if observed else (None if primary else 0)
    print(json.dumps(dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        verified=verified,staged=len(staged),total=len(files),verified_bytes=verified_bytes,
        partial_bytes=parts,total_bytes=total,remaining_bytes=remaining,
        historical_MBps=round((parts+verified_bytes)/dt/1e6,2),limit_MBps=limit/1e6,
        first_minute_MBps=round(sample['avg_MBps'],2),window_s=seconds,completed_ranges_MBps=round(observed,2),
        min_hours=round(lower/3600,2),est_hours=estimate,other_est_hours=primary_eta,
        phase='navtrain' if training else 'other',navtrain_limit_MBps=ceiling(True)/1e6,groups=groups)))
if __name__=='__main__':main()
