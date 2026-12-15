"""Test ordering and per-lane caps locally, with no network requests or real downloads."""
import contextlib,io,sys,os,json,tempfile,subprocess
from pathlib import Path
sys.path.insert(0,'code')
import stream
from catalog import ROOT,write
from budget import train,ceiling,baseline

def main():
    limits={}
    cap=ceiling(False)
    assert cap==ceiling(True)
    for ending,want in [('navtest/assets/part008.tar.gz',cap//10),('navtrain/assets/part002.tar.gz',cap//10),
                        ('navtrain/configs.tar.gz',cap//10)]:
        item=next(r for r in stream.rows if r['path'].endswith(ending))
        args=['bash','-x',str(ROOT/'code/task-curl'),'--version','-o',f"tmp/parts/{item['sha256']}/0.writing"]
        test=subprocess.run(args,env=dict(os.environ,WORLDENGINE_WORKERS='10',WORLDENGINE_LANE_BPS=str(baseline(False)//10)),
                            capture_output=True,text=True,check=True)
        result=int(test.stderr.strip().splitlines()[-1].split('--limit-rate ')[1].split()[0])
        assert result==want
        limits[ending]=result
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as work:
        os.chdir(work)
        try:
            Path('work').mkdir()
            done=set()
            sequence=[]
            target=next(r['sha256'] for r in stream.rows if r['path'].endswith('navtest/assets/part014.tar.gz'))
            attempts=[];phases=[]
            def pump(row,workers):
                test=train(row)
                if test:sequence.append(stream.number(row))
                if test:assert all(r['sha256'] in done for r in stream.rows if not train(r))
                limit=min(ceiling(test),workers*int(os.environ['WORLDENGINE_LANE_BPS']))
                assert limit==cap
                if not phases or phases[-1]!=limit:phases.append(limit)
                return [row['path']]
            def certify(row,parts):
                if row['sha256']==target:
                    attempts.append('verify')
                    if len(attempts)==1:raise ValueError('deliberate checksum mismatch in dry run')
                done.add(row['sha256'])
            stream.ms={r['path']:r['sha256'] for r in stream.rows}
            stream.pump=pump;stream.certify=certify
            stream.ok=lambda r:r['sha256'] in done
            stream.emit=lambda:None
            with contextlib.redirect_stdout(io.StringIO()):stream.run(10,None,None,'fetch')
            assert sequence==list(range(129,0,-1))
            assert len(attempts)==2 and len(done)==160 and phases==[cap]
        finally:os.chdir(ROOT)
    report=dict(type='offline rate & retry test',lanes=10,shards=len(done),budget_Bps=phases,
                retry_count=len(attempts)-1,wrapper_Bps=limits)
    print(report);write(ROOT/'receipts/phase-tests.json',report)
if __name__=='__main__':main()
