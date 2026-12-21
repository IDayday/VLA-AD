import atexit,os,sys,time,json
from pathlib import Path
if Path(sys.argv[0]).name=='fit26.py' and sys.argv[1:2]==['fit']:
    start=time.monotonic()
    def save():
        t=sys.modules.get('torch')
        arg=lambda k:sys.argv[sys.argv.index(k)+1]
        dst=Path(os.environ['OUT'])/arg('--tier')/(arg('--arm')+'-'+arg('--seed'))
        if dst.is_dir() and t and t.cuda.is_initialized():
            (dst/'timing.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,
               allocated=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved(),
               torch=t.__version__,python=sys.version.split()[0],numpy=sys.modules['numpy'].__version__)))
    atexit.register(save)
