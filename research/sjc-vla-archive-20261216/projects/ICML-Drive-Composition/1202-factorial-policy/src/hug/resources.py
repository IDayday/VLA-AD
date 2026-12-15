"""Sample assigned physical accelerator utilization and application resident memory without changing the job."""
import argparse
import json
from pathlib import Path
import re
import socket
import statistics
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]/"logs/hug"


def read(path):
    try:
        return Path(path).read_text()
    except (OSError, UnicodeError):
        return ""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    p.add_argument("--samples",type=int,default=12)
    p.add_argument("--period",type=float,default=5.)
    p.add_argument("--until",help="Stop when this project-local run has produced its acceptance receipt")
    args=p.parse_args()
    if Path(args.output).name!=args.output:
        raise ValueError("Expected one filename")
    for i in range(args.samples):
        result=subprocess.run(["ppu-smi"],capture_output=True,text=True,timeout=15,check=True)
        gpu=[]
        for match in re.finditer(r"(\d+)MiB\s*/\s*(\d+)MiB\s*\|\s*([0-9.]+)%",result.stdout):
            used,total,util=match.groups()
            gpu.append(dict(used_mib=int(used),total_mib=int(total),util_pct=float(util)))
        if not gpu:
            raise ValueError("No PPU samples")
        processes=[]
        for pdir in Path("/proc").glob("[0-9]*"):
            cmd=read(pdir/"cmdline")
            if "/src/hug/" not in cmd or not any(path in cmd for path in ("run.py","actor.py")):
                continue
            s=read(pdir/"status")
            rss=re.search(r"^VmRSS:\s*(\d+) kB",s,re.M)
            if rss:
                io=read(pdir/"io")
                reads=re.search(r"^read_bytes:\s*(\d+)",io,re.M)
                processes.append(dict(pid=int(pdir.name),rss_mib=round(int(rss[1])/1024,1),
                                      read_bytes=int(reads[1]) if reads else None,
                                      worker="actor" if "actor.py" in cmd else "simulator"))
        stats=read("/sys/fs/cgroup/memory/memory.stat")
        cgroup={row.split()[0]:int(row.split()[1]) for row in stats.splitlines() if row.startswith(("total_rss ","total_cache ","total_inactive_file "))}
        cgroup.update(usage=int(read("/sys/fs/cgroup/memory/memory.usage_in_bytes") or 0),
                      limit=int(read("/sys/fs/cgroup/memory/memory.limit_in_bytes") or 0))
        row=dict(time=time.time(),host=socket.gethostname(),gpu=gpu,scientific_processes=processes,cgroup_bytes=cgroup)
        with (ROOT/args.output).open("a") as stream:
            stream.write(json.dumps(row,separators=(",",":"))+"\n")
        if args.until and (ROOT/args.until/"acceptance.json").is_file():
            break
        if i+1<args.samples:
            time.sleep(args.period)


if __name__=="__main__":
    main()
