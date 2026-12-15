"""Freeze, verify, select, or execute a named Edge policy without changing past versions."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK / 'checkpoints'
ACTIVE = TASK / 'ACTIVE.json'

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()

def save(path, value):
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    os.replace(f.name,path)

def read(path):
    return json.loads(path.read_text())

def files(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and p.name!='CHECKPOINT.json')

def checked(name):
    if not re.fullmatch(r'v[0-9]{3,}-[a-z0-9-]+',name):
        raise ValueError(f'Invalid checkpoint name {name}')
    return ROOT/name

def verify(name):
    folder=checked(name)
    m=read(folder/'CHECKPOINT.json')
    if m['id']!=name or {str(p.relative_to(folder)):digest(p) for p in files(folder)}!=m['sha256']:
        raise ValueError(f'Checkpoint checksum mismatch in {folder}')
    return m

def check_default_planner(folder):
    contract = TASK / 'records/native-contract/CONTRACT.json'
    if contract.exists() and read(folder / 'policy/config.json').get('planner_contract') != 'stock-edge-input-only-v1':
        raise ValueError('默认规划器须使用原生 2 Edge 输入校准版本。历史实验可通过 run 版本名 单独重放。')

def freeze(a):
    dst=checked(a.id)
    if dst.exists():
        raise FileExistsError(dst)
    parent_digest=None
    if a.parent:
        verify(a.parent)
        parent_digest=digest(checked(a.parent)/'CHECKPOINT.json')
    elif any(ROOT.glob('v*/CHECKPOINT.json')):
        raise ValueError('A successor requires a parent')
    scratch=Path(tempfile.mkdtemp(prefix='.freeze-',dir=ROOT))
    try:
        for folder in ['policy','manifests']:
            shutil.copytree(TASK/folder,scratch/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        copied={str(p.relative_to(scratch)):digest(p) for p in files(scratch)}
        old=read(checked(a.parent)/'CHECKPOINT.json')['sha256'] if a.parent else {}
        m=dict(id=a.id,parent=a.parent,parent_sha256=parent_digest,created=now(),change=a.reason,
               changed_paths=sorted(k for k in old.keys()|copied.keys() if old.get(k)!=copied.get(k)),sha256=copied)
        save(scratch/'CHECKPOINT.json',m)
        os.rename(scratch,dst)
        for p in dst.rglob('*'):
            p.chmod(0o555 if p.is_dir() else 0o444)
        dst.chmod(0o555)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    print(a.id,digest(dst/'CHECKPOINT.json'))

def activate(name,reason):
    verify(name)
    check_default_planner(checked(name))
    history=read(ACTIVE)['history'] if ACTIVE.exists() else []
    version_hash=digest(checked(name)/'CHECKPOINT.json')
    history.append(dict(id=name,at=now(),sha256=version_hash,reason=reason))
    save(ACTIVE,dict(id=name,sha256=version_hash,history=history))
    print(name,reason)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='op',required=True)
    create=commands.add_parser('freeze')
    create.add_argument('id');create.add_argument('--parent');create.add_argument('--reason',required=True)
    v=commands.add_parser('verify');v.add_argument('id')
    act=commands.add_parser('activate');act.add_argument('id');act.add_argument('--reason',required=True)
    run=commands.add_parser('run');run.add_argument('id');run.add_argument('args',nargs=argparse.REMAINDER)
    a=parser.parse_args()
    if a.op in ('activate','freeze'):
        with (ROOT/'.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            freeze(a) if a.op=='freeze' else activate(a.id,a.reason)
        return
    active=read(ACTIVE) if a.id=='active' else None
    name=active['id'] if active else a.id
    verify(name)
    folder=checked(name)
    sha=digest(folder/'CHECKPOINT.json')
    if active and sha!=active['sha256']:
        raise ValueError('Active checkpoint digest changed')
    if active:
        check_default_planner(folder)
    if a.op=='verify':
        print(name,sha);return
    project=TASK.parent
    for f in read(folder/'policy/assets.json')['files']:
        p=project/'public/models/Alpamayo2-Edge'/f['name']
        st=p.stat()
        if st.st_size!=f['size'] or (st.st_mtime_ns!=f['mtime_ns'] and digest(p)!=f['sha256']):
            raise ValueError(f'Shared base model differs from the archived identity: {p}')
    env=dict(os.environ,ALPAMAYO_ROOT=str(project),EDGE_ARCHIVE_SHA256=sha,EDGE_CACHE=str(TASK/'work/cache'))
    os.execvpe('bash',['bash',str(folder/'policy/launch.sh'),*a.args],env)
if __name__=='__main__':
    main()
