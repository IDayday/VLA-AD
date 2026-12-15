"""Apply an explicit overlay to a verified parent and seal it as a new checkpoint."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import tempfile

from checkpoint import ROOT,checked,digest,files,now,read,save,verify

def fork(parent,name,overlay,reason):
    verify(parent);previous=checked(parent);target=checked(name);overlay=Path(overlay)
    if not overlay.is_dir() or not any(p.is_file() for p in overlay.rglob('*')):raise ValueError('Empty policy overlay')
    with (ROOT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if target.exists():raise FileExistsError(target)
        scratch=Path(tempfile.mkdtemp(prefix='.branch-',dir=ROOT))
        try:
            for directory in (previous,overlay):
                for p in files(directory):
                    if p.is_symlink():raise ValueError('Archive material must be regular files')
                    rel=p.relative_to(directory)
                    if rel.parts[0] not in ('policy','training','manifests'):raise ValueError(rel)
                    out=scratch/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
            copied={str(p.relative_to(scratch)):digest(p) for p in files(scratch)}
            old=read(previous/'CHECKPOINT.json')['sha256']
            diffs=sorted(k for k in old.keys()|copied.keys() if old.get(k)!=copied.get(k))
            if not diffs:raise ValueError('Identical to parent')
            save(scratch/'CHECKPOINT.json',dict(id=name,parent=parent,parent_sha256=digest(previous/'CHECKPOINT.json'),
                 created=now(),change=reason,changed_paths=diffs,sha256=copied))
            os.rename(scratch,target)
            for p in target.rglob('*'):p.chmod(0o555 if p.is_dir() else 0o444)
            target.chmod(0o555)
        finally:
            if scratch.exists():shutil.rmtree(scratch)
    verify(name)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('parent');p.add_argument('version');p.add_argument('overlay',type=Path);p.add_argument('--reason',required=True)
    a=p.parse_args();fork(a.parent,a.version,a.overlay,a.reason)
