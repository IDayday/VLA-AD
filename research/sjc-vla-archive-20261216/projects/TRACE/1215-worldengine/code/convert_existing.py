"""Build only locally verified assets in this delivery, using approved pool sessions and no DLC GPU."""
from ingest import eligible,staging,place,base
from catalog import ROOT,write
from submit_cpu import build
from nodes import approved,live
from watch import locked
from pathlib import Path
import os, time, fcntl, json,errno

def read(p):return json.loads(Path(p).read_text())
def process(sha):
    proof=ROOT/f'receipts/extracted/{sha}.json'
    target=ROOT/f'receipts/scenes/{sha}.json'
    if target.exists():return True
    if not proof.is_file():
        if not locked('unpack'):raise RuntimeError('check local unpack '+sha)
        return False
    spec=read(proof)
    assert spec['source']==eligible[sha] and spec['verified'] and spec['sha256']==sha
    split=spec['source'].split('/')[3]
    name='trace-we1215-'+split+'-'+Path(spec['source']).name.split('.')[0]+'-v1'
    result=base/'results'/(name+'.json')
    if result.is_file():
        data=read(result)
        if data['status']!='COMPLETE':raise ValueError('review conversion result '+name)
        place(sha,spec,staging())
        return True
    if not (ROOT/'receipts/submissions'/(name+'.json')).exists() and not (base/'tasks'/(name+'.json')).exists():
        permitted=read(ROOT/'receipts/probe-nodes.json')
        hosts=list(live())
        assert hosts and all(v['job'] in approved and any(all(v[k]==w[k] for k in ('job','node','session','fingerprint')) for w in permitted) for v in hosts)
        if not any(v['cpus']>=10 and v['mem']>=72 and v['mode']=='production' for v in hosts):return False
        build(sha)
    return False

def main():
    os.chdir(ROOT)
    lock=open('work/ingest.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    todo=[r['sha256'] for r in read('receipts/initial-existing.json')['sources'] if r['sha256'] in eligible]
    assert len(todo)==12
    while True:
        assert Path('work/fetch.pause').is_file() and not locked('fetch')
        try:
            if all(process(sha) for sha in todo):break
        except OSError as e:
            if e.errno not in (errno.ESTALE,errno.EAGAIN,errno.ETIMEDOUT):raise
        time.sleep(12)
    write('receipts/existing-conversion.json',dict(at=time.time(),parts=todo))
    print('accepted',len(todo))
if __name__=='__main__':main()
