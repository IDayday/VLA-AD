"""Read matching 10 Hz samples directly from local uncompressed nuPlan test-camera TAR files."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import pickle
import sqlite3
import tarfile

from cohorts import TASK
sys_path=TASK.parent/'1121-first-baselines/code/navsim_r2'
import sys
sys.path.insert(0,str(sys_path))
from contract import read,write,retry

root=TASK/'work/frequency'
blobs=root/'raw-test/blobs'

def mapping(c):
    log=c['log_name']
    frames=pickle.loads(retry(Path(c['raw_path']).read_bytes))
    frame=frames[c['frame_index']]
    assert frame['token']==c['token']
    t0=int(frame['timestamp'])
    dbpath=Path('/mnt/data/nuplan-full/full_root/splits/test')/(log+'.db')
    if not dbpath.is_file():return None
    cams={}
    current={}
    with sqlite3.connect(f'file:{dbpath}?mode=ro&immutable=1',uri=True) as db:
        for camera in ['CAM_F0','CAM_L0','CAM_R0']:
            name=frame['cams'][camera]['data_path']
            anchor=db.execute('select timestamp,camera_token from image where token=?',(bytes.fromhex(Path(name).stem),)).fetchone()
            if anchor is None or anchor[0]>t0 or t0-anchor[0]>100000:return None
            images=db.execute('select timestamp,filename_jpg from image where camera_token=? and timestamp between ? and ? order by timestamp',(anchor[1],anchor[0]-350000,anchor[0])).fetchall()
            if not images:return None
            cam={}
            for off in [-300000,-200000,-100000,0]:
                t,path=min(images,key=lambda r:abs(r[0]-anchor[0]-off))
                if abs(t-anchor[0]-off)>50000 or (off==0 and path!=name):return None
                cam[str(off)]=[t,str(blobs/path)]
            cams[camera]=cam
            current[name]=hashlib.sha256(retry((Path(c['sensor_root'])/name).read_bytes)).hexdigest()
    return dict(c,dense=cams,t0=t0,db=str(dbpath)),current

def header(buf):
    try:return tarfile.TarInfo.frombuf(buf,'utf8','strict')
    except (tarfile.TarError,ValueError):return None

def find_header(fd,off,size):
    while off<size:
        buf=os.pread(fd,min(512*1024,size-off),off)
        for pos in range(257,len(buf)-254,512):
            if buf[pos:pos+5]==b'ustar':
                start=pos-257
                item=header(buf[start:start+512])
                if item is not None:return off+start,item
        off+=len(buf)
    return None

def prefix(member):
    parts=Path(member.name).parts
    return '/'.join(parts[1:3])

def collect(archive,wanted,checks):
    prefixes={str(Path(k).parent) for k in wanted}
    logs={key.split('/')[0] for key in prefixes}
    found={}
    fd=os.open(archive,os.O_RDONLY)
    try:
        size=archive.stat().st_size
        points=[]
        for loc in range(0,size,32*1024*1024):
            entry=find_header(fd,loc,size)
            if entry and (not points or entry[0]!=points[-1][0]):points.append(entry)
        points.append((size,None))
        for (off,a),(stop,b) in zip(points,points[1:]):
            pa=prefix(a);pb=prefix(b) if b else ''
            # TAR creation visits one camera directory at a time. Scan every
            # group boundary for target logs, including short cameras between probes.
            if pa not in prefixes and pb not in prefixes and not (pa!=pb and any(p.split('/')[0] in logs for p in [pa,pb])):continue
            while off<stop:
                item=header(os.pread(fd,512,off))
                if not item:break
                key='/'.join(Path(item.name).parts[1:])
                if item.isfile() and key in wanted:
                    data=os.pread(fd,item.size,off+512)
                    if len(data)!=item.size:raise IOError('Short TAR member '+key)
                    digest=hashlib.sha256(data).hexdigest()
                    if key in checks and checks[key]!=digest:raise ValueError('Anchor pixels differ '+key)
                    target=blobs/key
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes(data)
                    found[key]=[str(archive),off+512,item.size,digest]
                off+=512+((item.size+511)//512)*512
    finally:os.close(fd)
    return found

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=TASK/'work/holdout.json')
    parser.add_argument('--output',type=Path,help='Fresh task-local directory for extracted pixels and manifest.json')
    args=parser.parse_args()
    destination=args.output.resolve() if args.output else root/'raw-test'
    if not destination.is_relative_to(TASK) or (args.output and destination.exists()):
        parser.error('Provide a new directory inside the task package')
    if not args.output and args.manifest.resolve()!=(TASK/'work/holdout.json').resolve():
        parser.error('Provide --output when preparing a custom manifest')
    blobs=destination/'blobs'
    by_log=defaultdict(list)
    for case in read(args.manifest):by_log[case['log_name']].append(case)
    groups=[];checks={};excluded={}
    for log,cases in by_log.items():
        batch=[mapping(c) for c in cases]
        if all(batch):
            groups.append([r for r,_ in batch])
            for _,anchors in batch:checks.update(anchors)
        else:excluded[log]='DB, clock grid or identical causal current frame unavailable'
    wanted={str(Path(path).relative_to(blobs)) for group in groups for c in group for cam in c['dense'].values() for t,path in cam.values()}
    archives=sorted(Path('/mnt/data/nuplan/nuplan_data').glob('nuplan-v1.1_test_camera_*.zip'))
    assert len(archives)==12
    found={}
    known=root/'raw-test/offsets.json'
    if args.output and known.is_file():
        prior=read(known)
        for key in wanted & prior.keys():
            archive,offset,size,expected=prior[key]
            with Path(archive).open('rb') as source:
                source.seek(offset)
                data=source.read(size)
            if len(data)!=size or hashlib.sha256(data).hexdigest()!=expected or (key in checks and expected!=checks[key]):
                raise ValueError('Previously indexed raw member no longer matches '+key)
            target=blobs/key
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
            found[key]=prior[key]
    missing=wanted-found.keys()
    if missing:
        with ThreadPoolExecutor(8) as threads:
            for data in threads.map(lambda p:collect(p,missing,checks),archives):
                if set(data)&set(found):raise ValueError('Duplicate archive entry')
                found.update(data)
    available=[]
    for group in groups:
        if all(str(Path(path).relative_to(blobs)) in found for c in group for cam in c['dense'].values() for t,path in cam.values()):
            available.extend(group)
        else:excluded[group[0]['log_name']]='required JPEG not located in test-camera archives'
    write(destination/'offsets.json',found)
    write(destination/'coverage.json',dict(quota=len(by_log),eligible=len(groups),used=len({c['log_name'] for c in available}),wanted=len(wanted),found=len(found),excluded=excluded))
    if not available:raise ValueError('No eligible matched images')
    write(destination/'manifest.json',available)
    if not args.output:
        if len(available)<16:raise ValueError('Insufficient cases for the scheduled 16-device experiment')
        write(root/'holdout.json',available)
        view=root/'work'
        for name in ['holdout','holdout.json']:
            if not (view/name).is_symlink():(view/name).symlink_to('../'+name)
    write(destination/'ACCEPTED.json',dict(status='accepted',cases=len(available)))
