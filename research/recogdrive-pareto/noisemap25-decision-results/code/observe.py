"""Optional sitecustomize for the worker process. No changes to data or updates."""
import sys,os,time,json,atexit
from pathlib import Path
if Path(sys.argv[0]).name=='judge25.py' and len(sys.argv)>2 and sys.argv[1]=='fit':
    dest=Path(sys.argv[2])
    rank=int(os.getenv('RANK','0'))
    start=time.monotonic()
    def report():
        t=sys.modules.get('torch')
        if t and dest.is_dir() and t.cuda.is_initialized():
            d=dict(seconds=time.monotonic()-start,rank=rank,peak_allocated=t.cuda.max_memory_allocated(),
                   peak_reserved=t.cuda.max_memory_reserved(),device=t.cuda.get_device_name(),
                   torch=t.__version__,python=sys.version.split()[0],numpy=sys.modules['numpy'].__version__)
            (dest/f'timing-{rank}.json').write_text(json.dumps(d)+'\n')
    atexit.register(report)
