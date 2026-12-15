"""Submit only verified shards to the existing public pool. Release only certified per-token files into hidden staging."""
import argparse,concurrent.futures as cf,json,time,os,errno,hashlib,fcntl,sys
from pathlib import Path
from catalog import ROOT,write
from unpack import staging,member
from submit_cpu import build
from nodes import live,base,approved
from fetch import rows,log,digest
os.chdir(ROOT)
eligible={r['sha256']:r['path'] for r in rows if ('assets/navtrain/assets/part' in r['path'] or 'assets/navtest/assets/part' in r['path'])}

def place(sha,spec,team):
    split=spec['source'].split('/')[3]
    work=ROOT/'work/build'/split/sha
    stats=json.loads((work/'summary.json').read_text())
    assert stats['part']==sha and stats['failed']==0 and stats['built']==stats['expected']
    configs=json.loads((ROOT/'receipts'/f'{split}-configs.json').read_text())
    expect={t:k for k in spec['units'] for t in configs[k]['tokens']}
    chunks={}; bad=[]
    for unit in spec['units']:
        proof=json.loads((work/'receipts'/(unit+'.json')).read_text())
        if proof['errors']:bad+=proof['errors']
        for r in proof['records']:
            assert r['token'] not in chunks and r['unit']==unit==expect[r['token']] and r['length']>=12 and len(r['cameras'])==8
            chunks[r['token']]=r
    assert not bad and chunks.keys()==expect.keys() and len(chunks)==stats['built']
    def copy_one(token):
        src=work/'chunks'/(token+'.pkl')
        row=chunks[token]
        rel=f'data/sim_engine/scenarios/original/{split}/chunks/{token}.pkl'
        with src.open('rb') as f:
            if member(team,rel,f,row['size'])!=row['sha256']:raise ValueError(token)
        return row['size']
    with cf.ThreadPoolExecutor(4) as pool:total=sum(pool.map(copy_one,chunks))
    write(ROOT/'receipts/scenes'/(sha+'.json'),dict(**stats,files=chunks,bytes=total))
    log('scenes staged',sha,split,len(chunks),total)
def dispatch():
    lock=open('work/ingest.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    team=staging();(ROOT/'receipts/scenes').mkdir(exist_ok=True,parents=True)
    authorized=json.loads((ROOT/'receipts/probe-nodes.json').read_text())
    sessions={(r['job'],r['session']) for r in authorized}
    while True:
        try:
            todo=[s for s in eligible if not (ROOT/f'receipts/scenes/{s}.json').exists()]
            if not todo:break
            for sha in todo:
                proof=ROOT/f'receipts/extracted/{sha}.json'
                if not proof.is_file():continue
                spec=json.loads(proof.read_text());path=eligible[sha]
                assert spec['verified'] and spec['source']==path
                name='trace-we1215-'+path.split('/')[3]+'-'+Path(path).name.split('.')[0]+'-v1'
                result=base/'results'/(name+'.json')
                if result.exists():
                    receipt=json.loads(result.read_text())
                    if receipt['status']!='COMPLETE':
                        err=ROOT/'receipts/faults'/(name+'.json')
                        if not err.exists():
                            write(err,dict(shard=sha,name=name,status=receipt['status']))
                            log('review needed',sha,receipt['status'])
                        continue
                    place(sha,spec,team)
                elif not (base/'tasks'/(name+'.json')).exists() and not (ROOT/'receipts/submissions'/(name+'.json')).exists():
                    hosts=list(live())
                    if not hosts or not all((r['job'],r['session']) in sessions and r['job'] in approved for r in hosts):
                        log('waiting for authorized pool',sha);continue
                    build(sha)
            time.sleep(45)
        except OSError as e:
            if e.errno not in (errno.ESTALE,errno.EIO,errno.EAGAIN,errno.ETIMEDOUT):raise
            log('retry transient I/O',repr(e));time.sleep(30)
    write(ROOT/'receipts/ingest.json',dict(parts=len(eligible),done=time.time()))
if __name__=='__main__':dispatch()
