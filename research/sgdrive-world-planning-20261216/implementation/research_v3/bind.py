"""Bind the existing frozen train-only roster to NAVSIM v1 full-reference contexts."""
import ast,json,os,sqlite3,sys,fcntl,time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
D=ROOT.parent
TRAIN=D/'research_v2'
DATA=D.parent/'qwen_drive_64_wta_20261128/data'
DB=DATA/'navtrain_v2/scenes.sqlite'
INV=DATA/'metric_v1_inventory.json'
SOURCE=D/'scripts/intent_model.py'
N=103288
STARTS=range(0,N,16)
COMPONENTS=['NC','DAC','DDC','TTC','progress','comfort']

def host():
    assert __debug__ and os.uname().nodename==os.environ['EVAL_HOST']
    assert Path(os.environ['EVAL_NAMESPACE_FILE']).read_text().strip()==os.environ['EVAL_NAMESPACE']
    assert os.environ['EVAL_CGROUP_ID'] in Path('/proc/self/cgroup').read_text()
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def atomic(p,x):
    tmp=p.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def stat(p):
    s=Path(p).stat()
    return [s.st_size,s.st_mtime_ns]
def expansion():
    src=SOURCE.read_text()
    func,=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='expand']
    return ast.get_source_segment(src,func)
def bind():
    host()
    assert not (ROOT/'sources.json').exists()
    start=time.monotonic()
    spec=read(TRAIN/'train.json')
    assert Path(spec['db']).samefile(DB) and spec['eligible']==spec['total']==N
    assert spec['test_session_intersection']==spec['excluded']==0
    denied=set(spec['excluded_sessions'])
    inv=read(INV)
    assert inv['state']=='passed' and inv['present']==inv['expected']==N and not inv['missing']
    rec={x['token']:x for x in inv['records']}
    assert len(rec)==len(inv['records'])==N
    with sqlite3.connect(f'file:{DB}?mode=ro&immutable=1',uri=True) as con:
        q="""select token,log_name,json_extract(payload,'$.timestamp'),json_extract(payload,'$.split'),
                  json_extract(payload,'$.partition') from scenes"""
        stamps={t:(l,int(ts),s,p) for t,l,ts,s,p in con.execute(q)}
    assert len(stamps)==N and rec.keys()==stamps.keys()
    logs=set();tokens=set();roots=Counter();parts=Counter();samples={}
    raw=ROOT/'inventory.tmp'
    with (TRAIN/'train.jsonl').open() as f,raw.open('w') as fp:
        for i,line in enumerate(f):
            row=json.loads(line)
            t,l=row['token'],row['log_name']
            assert t not in tokens and '_'.join(l.split('_')[:2]) not in denied
            tokens.add(t);logs.add(l)
            x=rec[t];p=Path(x['path'])
            assert x['log_name']==l and p.parts[-4:]==(l,'unknown',t,'metric_cache.pkl')
            label=stamps[t]
            assert label[:3]==(l,int(x['timestamp']),'navtrain') and label[3] in ('train','validation')
            base=str(p.parents[3])
            roots[base]+=1;parts[label[3]]+=1
            d=samples.setdefault(base,{})
            if len(d)<200:d.setdefault(l,i)
            fp.write(json.dumps([t,l,x['timestamp'],str(p)])+'\n')
    assert len(logs)==spec['unique_logs']==1192 and len(tokens)==N
    raw.replace(ROOT/'inventory.jsonl')
    (ROOT/'expand_frozen.txt').write_text(expansion())
    files=[DB,INV,TRAIN/'train.jsonl',TRAIN/'train.json',ROOT/'inventory.jsonl',ROOT/'expand_frozen.txt']
    output=dict(utc=now(),argv=sys.argv,eligible=N,logs=len(logs),cache_roots=dict(roots),
                original_partition_counts=dict(parts),split='Full Navtrain. No new development set.',
                denied_session_intersection=0,seconds=time.monotonic()-start,
                official_source=inv['source'],bindings={str(f):stat(f) for f in files})
    atomic(ROOT/'sources.json',output)
    print(output,flush=True)
if __name__=='__main__':
    with (ROOT/'bind.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bind()
