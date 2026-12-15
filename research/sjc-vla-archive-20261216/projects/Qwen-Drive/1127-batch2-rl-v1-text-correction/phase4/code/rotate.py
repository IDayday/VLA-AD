"""Gracefully drain the four resident workers and preserve all requests across restarts."""
from pathlib import Path
import sys,time
from state import DATA,read,write
def drain(pid,cooperative=False):
    cmd=Path(f'/proc/{pid}/cmdline')
    assert cmd.exists() and b'phase4/code/service.py' in cmd.read_bytes()
    hold=DATA/'rotation-hold';hold.mkdir(exist_ok=True)
    (DATA/'rotate').touch();(DATA/'stop').touch()
    while cmd.exists() and b'phase4/code/service.py' in cmd.read_bytes():
        if cooperative:
            time.sleep(.6);continue
        for name in ('incoming','screen-incoming'):
            for f in (DATA/name).glob('*.json'):
                dest=hold/f.name if name=='incoming' else DATA/'screen-hold'/f.name
                dest.parent.mkdir(exist_ok=True)
                try:f.rename(dest)
                except FileNotFoundError:pass
        time.sleep(.6)
    (DATA/'stop').unlink(missing_ok=True);(DATA/'rotate').unlink(missing_ok=True)
    for name,q,completed in [('rotation-hold','incoming','decision.json'),('screen-hold','screen-incoming','screen-scores.json')]:
        for f in (DATA/name).glob('*.json'):
            if (Path(read(f))/completed).exists():f.unlink(missing_ok=True)
            else:f.rename(DATA/q/f.name)
if __name__=='__main__':drain(int(sys.argv[1]),'--cooperative' in sys.argv[2:])
