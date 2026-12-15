"""Use NVML directly, buffering samples so no per-step load hits storage."""
import csv,os,sys,time,threading
from pathlib import Path
import pynvml as nv
class Samples(threading.Thread):
    def __init__(self,devices):
        super().__init__(daemon=True)
        self.samples=[]
        self.stop=threading.Event()
        nv.nvmlInit()
        self.handles={i:nv.nvmlDeviceGetHandleByIndex(int(i)) for i in devices}
        self.info={i:dict(uuid=str(nv.nvmlDeviceGetUUID(h)),name=str(nv.nvmlDeviceGetName(h)),memory=nv.nvmlDeviceGetMemoryInfo(h).total//2**20) for i,h in self.handles.items()}
        self.error=None
    def run(self):
        try:
            stat=Path('/sys/fs/cgroup/memory/memory.stat')
            if not stat.exists():stat=Path('/sys/fs/cgroup/memory.stat')
            while not self.stop.is_set():
                at=time.monotonic()
                stats=dict(s.split() for s in stat.read_text().splitlines())
                rss=int(stats.get('rss',stats.get('anon','0')))//2**20
                for i,h in self.handles.items():
                    self.samples.append([at,i,nv.nvmlDeviceGetUtilizationRates(h).gpu,nv.nvmlDeviceGetMemoryInfo(h).used//2**20,rss])
                self.stop.wait(.35)
        except BaseException as exc:self.error=exc
    def close(self,dest):
        self.stop.set();self.join()
        with Path(dest).open('x') as f:
            w=csv.writer(f);w.writerow(['time','device','util','mib','rss']);w.writerows(self.samples)
        if self.error:raise self.error
