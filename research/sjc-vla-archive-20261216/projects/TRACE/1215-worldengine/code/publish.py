"""Build, verify and expose the initial snapshot. Later updates only add verified navigation data."""
import os,json,fcntl,time,subprocess,stat,hashlib,uuid,re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from catalog import ROOT,write
from unpack import staging,TEAM,digest
from verify_release import check,read

def release_root():
    rec=ROOT/'receipts/snapshot.json'
    if not rec.is_file():
        if TEAM.is_symlink() or TEAM.exists():raise FileExistsError(TEAM)
        dst=TEAM.parent/('.WorldEngine-release-'+uuid.uuid4().hex)
        dst.mkdir(mode=0o700)
        write(rec,dict(path=str(dst),inode=dst.stat().st_ino))
    spec=json.loads(rec.read_text())
    dst=Path(spec['path'])
    assert dst.parent==TEAM.parent and re.fullmatch(r'\.WorldEngine-release-[0-9a-f]{32}',dst.name)
    if TEAM.exists() or TEAM.is_symlink():
        if TEAM.is_symlink() or TEAM.stat().st_ino!=spec['inode'] or dst.exists():raise FileExistsError(TEAM)
        return TEAM
    if dst.is_symlink() or dst.stat().st_ino!=spec['inode']:raise RuntimeError('release inode changed')
    return dst

def atomic_manifest(root,rel,payload):
    obj=root/'manifests'/rel
    if obj.is_symlink():raise ValueError(rel)
    blob=(json.dumps(payload,ensure_ascii=False,indent=1)+'\n').encode()
    if obj.exists() and obj.read_bytes()==blob:
        if root!=TEAM:obj.chmod(0o644)
        return
    tmp=obj.with_name('.'+obj.name+'.'+uuid.uuid4().hex)
    with tmp.open('xb') as out:
        out.write(blob);out.flush();os.fsync(out.fileno())
    if tmp.read_bytes()!=blob:raise IOError(obj)
    tmp.chmod(0o644);tmp.replace(obj)
    if obj.read_bytes()!=blob:raise IOError(obj)

def files_to_link(dst,manifest):
    src=staging();software=read('receipts/software.json')
    if dst==TEAM:
        if json.loads((TEAM/'manifests/software.json').read_text())!=software:raise ValueError('runtime changed')
        old=json.loads((TEAM/'manifests/data-files.json').read_text())
        for name,val in old.items():
            if manifest['data-files.json'].get(name)!=val:raise ValueError('removal or replacement: '+name)
    else:old={}
    previous=dst/'manifests/software.json'
    prior_sw=json.loads(previous.read_text()) if previous.exists() and dst!=TEAM else {}
    prefixes=tuple(f'data/sim_engine/{item}/{sp}/{folder}/' for sp in ('navtrain','navtest')
                   for item,folder in [('assets','assets'),('scenarios/original','chunks')])
    def install(pair):
        name,info=pair
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError(name)
        source=src/name;target=dst/name
        if dst==TEAM and not name.startswith(prefixes):
            raise ValueError('unexpected addition '+name)
        if dst not in target.parent.resolve().parents and dst!=target.parent.resolve():raise ValueError(name)
        target.parent.mkdir(exist_ok=True,parents=True)
        if 'target' in info:
            link=info['target']
            if not name.startswith('data/raw/') or not link.startswith('/mnt/data/') or os.readlink(source)!=link:raise ValueError(name)
            if not target.is_symlink():target.symlink_to(link)
            if os.readlink(target)!=link or not target.exists():raise ValueError(name)
            return
        if target.is_symlink() or source.is_symlink() or not source.is_file() or source.stat().st_size!=info['bytes']:
            raise ValueError(name)
        if not target.exists():os.link(source,target,follow_symlinks=False)
        if not target.samefile(source):
            # Replace a tracked preview file only after authenticating both versions.
            if (dst==TEAM or name not in software or name not in prior_sw
                    or prior_sw[name].get('sha256')!=digest(target)
                    or info['sha256']!=digest(source)):raise IOError(name)
            tmp=target.with_name('.'+target.name+'.'+uuid.uuid4().hex)
            os.link(source,tmp,follow_symlinks=False)
            tmp.replace(target)
        if not target.samefile(source) or target.stat().st_size!=info['bytes']:raise IOError(name)
        if not target.stat().st_mode&stat.S_IROTH:raise PermissionError(name)
        if name in software and digest(target)!=info['sha256']:raise IOError(name)
    if dst!=TEAM:
        with ThreadPoolExecutor(8) as pool:list(pool.map(install,software.items()))
        atomic_manifest(dst,'software.json',software)
    extra={name:dict(bytes=val[0],sha256=val[1]) for name,val in manifest['data-files.json'].items() if name not in old}
    if dst==TEAM:
        # Build every new 3D unit under the private parent, then make it visible in one rename.
        folders={str(Path(*Path(name).parts[:6])) for name in extra if name.startswith(('data/sim_engine/assets/navtrain/assets/','data/sim_engine/assets/navtest/assets/'))}
        for folder in sorted(folders):
            if len(Path(folder).parts)!=6:raise ValueError(folder)
            unit=dst/folder;source=src/folder
            if unit.is_symlink():raise ValueError(unit)
            if unit.exists():continue
            tmp=src/('.unit-'+uuid.uuid4().hex);tmp.mkdir()
            for name,info in extra.items():
                if not name.startswith(folder+'/'):continue
                f=src/name
                if f.is_symlink() or not f.is_file() or f.stat().st_size!=info['bytes']:raise ValueError(f)
                dest=tmp/Path(name).relative_to(folder);dest.parent.mkdir(exist_ok=True,parents=True)
                os.link(f,dest)
            for where,_,_ in os.walk(tmp,topdown=False):Path(where).chmod(0o755)
            reserve_rename(tmp,unit)
    with ThreadPoolExecutor(8) as pool:list(pool.map(install,extra.items()))
    if dst!=TEAM:
        found=set()
        for sub in ('data/alg_engine','data/sim_engine'):
            for where,dirs,names in os.walk(dst/sub):
                if any((Path(where)/x).is_symlink() for x in dirs+names):raise ValueError(where)
                found.update(str((Path(where)/n).relative_to(dst)) for n in names)
        if found!=manifest['data-files.json'].keys():raise ValueError('unexpected data files in release snapshot')
        for where,dirs,names in os.walk(dst,topdown=False):
            d=Path(where)
            if d!=dst and not d.is_symlink():d.chmod(0o755)
    for name,content in manifest.items():
        atomic_manifest(dst,name,content)
    print('publication candidate',manifest['publication.json']['scenes'],'new files',len(extra),flush=True)

def reserve_rename(old,new):
    if new.exists() or new.is_symlink():raise FileExistsError(new)
    inode=old.stat().st_ino
    new.mkdir(mode=0o700)
    empty=new.lstat().st_ino
    try:
        if new.is_symlink() or new.lstat().st_ino!=empty or any(new.iterdir()):raise RuntimeError('lost target reservation')
        os.rename(old,new)
    except BaseException:
        if not new.is_symlink() and new.lstat().st_ino==empty and not any(new.iterdir()):new.rmdir()
        raise
    assert new.stat().st_ino==inode

def exercise(dst,tag):
    name=tag+'-'+uuid.uuid4().hex[:8]
    subprocess.run(['/bin/bash','tests/from_team.sh',name],env=dict(os.environ,WE_TEST_ROOT=str(dst)),check=True)
    test=read(f'work/team-{name}/accepted.json')
    assert test['images']==128 and all(i['matched'] for i in test['versions'].values())
    return dict(test=test,run=name,at=time.time())

def main(preview=False):
    os.chdir(ROOT)
    gate=open('work/publish.lock','a+');fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=check(preview);report=manifest['publication.json']
    for name in ('parity-v1','parity-v2'):
        assert max(read('receipts/'+name+'.json')['diff'].values())<1e-7
    assert all(i['matched'] for i in read('work/team-hidden/accepted.json')['versions'].values())
    assert read('receipts/bwm-smoke.json')['variant_count']>0
    dst=release_root()
    if preview and dst==TEAM:raise ValueError('cannot preview in published data')
    if dst==TEAM and (ROOT/'receipts/released.json').is_file():
        prior=read('receipts/released.json')
        assert prior['inode']==dst.stat().st_ino and set(prior['sources'])<=set(report['sources'])
    files_to_link(dst,manifest)
    if preview:
        write('receipts/preview.json',report)
        return
    if dst!=TEAM:
        write('receipts/snapshot-test.json',exercise(dst,'snapshot'))
        reserve_rename(dst,TEAM)
        TEAM.chmod(0o755)
        write('receipts/renamed.json',dict(root=str(TEAM),inode=TEAM.stat().st_ino,at=time.time()))
    if not (ROOT/'receipts/team-test.json').exists():
        write('receipts/team-test.json',exercise(TEAM,'final'))
    test=read('receipts/team-test.json')
    assert json.loads((TEAM/'manifests/publication.json').read_text())==report
    write('receipts/release-qa.json',report)
    write('receipts/recovered-frames.json',manifest['recovered-frames.json'])
    write('receipts/released.json',dict(path=str(TEAM),inode=TEAM.stat().st_ino,verified_at=time.time(),
                                        test=test['test'],sources=report['sources'],scenes=report['scenes'],full=report['full']))
    print('published',report['scenes'],'full',report['full'],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview',action='store_true')
    mode.add_argument('--release',action='store_true')
    main(p.parse_args().preview)
