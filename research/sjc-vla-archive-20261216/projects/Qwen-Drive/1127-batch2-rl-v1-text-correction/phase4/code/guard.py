"""Retry a campaign child only on transient filesystem errors, retaining its entire log."""
from pathlib import Path
import subprocess,sys,time
def main():
    script,logpath,*options=sys.argv[1:]
    log=Path(logpath)
    while True:
        with log.open('ab') as output:
            start=output.tell()
            result=subprocess.run([sys.executable,'-B',script,*options],stdout=output,stderr=subprocess.STDOUT)
        if result.returncode==0:return
        with log.open('rb') as f:
            f.seek(max(start,log.stat().st_size-4000));last=f.read()
        vanished_marker=(b'FileNotFoundError' in last and (b'/work/incoming/' in last or b'/work/screen-incoming/' in last))
        if not vanished_marker and not any(s in last for s in (b'Stale file handle',b'Input/output error',b'Connection timed out')):sys.exit(result.returncode)
        time.sleep(3)
if __name__=='__main__':main()
