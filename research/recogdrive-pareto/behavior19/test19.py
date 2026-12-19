from planner19 import *
import traceback
def unit(i):
    try:
        a=solve19(i)
        for l in a['labels']:assert l['gap']>=.1 and all(l['raw'][k]==1 for k in (0,1,2,3,5))
        return a
    except Exception:
        print(i,traceback.format_exc(),flush=True)
        raise
def run(group,name,n,workers):
    jobs=[r['row']for r in map(json.loads,open(HERE19/'survey.jsonl')) if r['split']==group and r['adj']>0 and r['speed']>=4 and r['sleft']>=r['speed']*3+2]
    if n:jobs=jobs[:n]
    print('jobs',len(jobs),jobs[:3],flush=True)
    dest=HERE19/name;dest.mkdir(exist_ok=True)
    done={int(f.name.split('.')[0]) for f in dest.glob('*.json.gz')}
    jobs=[i for i in jobs if i not in done]
    if not jobs:return
    load19()
    stage=Path('/tmp')/('recogdrive_behavior19_'+str(os.getpid()));stage.mkdir()
    def flush_local():
        for f in sorted(stage.glob('*.json.gz')):
            data=f.read_bytes()
            atomic_write(dest/f.name,data)
            assert report.read(dest/f.name)==data
            f.unlink()
    with mp.get_context('fork').Pool(workers,initializer=init)as pool:
        for k,z in enumerate(pool.imap_unordered(unit,jobs)):
            atomic_write(stage/(str(z['row'])+'.json.gz'),gzip.compress(json.dumps(z,allow_nan=False,default=lambda a:a.item()).encode(),compresslevel=1))
            if k%16==0:flush_local()
            if k%10==0:print(k,time.ctime(),[a['mode']for a in z['labels']][:6],flush=True)
    flush_local();stage.rmdir()
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
