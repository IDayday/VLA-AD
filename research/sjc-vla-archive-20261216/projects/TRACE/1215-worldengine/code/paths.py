from pathlib import Path
from catalog import ROOT,write
import json, os, sqlite3, re
def source(log,split):
    is_test=split.startswith('navtest')
    sp='test' if is_test else 'trainval'
    db=Path('/mnt/data/nuplan-full/full_root/splits')/sp/(log+'.db')
    if not db.is_file() and not is_test:
        db=Path('/mnt/data/nuplan/data/cache/train_boston')/(log+'.db')
    return db,Path('/mnt/data/navsim')/(sp+'_navsim_logs')/sp/(log+'.pkl'),Path('/mnt/data/navsim')/(sp+'_sensor_blobs')/sp/log
def main():
    records={}; errors=[]
    for split in ['navtrain','navtest']:
        rows=json.loads((ROOT/f'receipts/{split}-configs.json').read_text())
        for log in sorted(set(x['log'] for x in rows.values())):
            paths=source(log,split)
            if not all(p.is_file() and p.stat().st_size>0 for p in paths[:2]) or not paths[2].is_dir():errors.append(log);continue
            records[log]=dict(split=split,db=str(paths[0]),meta=str(paths[1]),sensor=str(paths[2]),bytes=paths[0].stat().st_size)
    write(ROOT/'receipts/logs.json',records)
    print(len(records),errors);assert not errors and len(records)==1328
    t=ROOT/'stage/data/raw';maps=Path('/mnt/data/navsim/maps')
    def link(src,dst):
        dst.parent.mkdir(exist_ok=True,parents=True)
        if not dst.is_symlink():dst.symlink_to(src)
        assert dst.resolve()==src.resolve()
    link(maps,t/'nuplan/dataset/maps')
    for sp in ['trainval','test']:
        for k,folder in [('navsim_logs','meta_datas'),('sensor_blobs','sensor_blobs')]:
            link(Path('/mnt/data/navsim')/(sp+'_'+k)/sp,t/'openscene-v1.1'/folder/sp)
    for log,d in records.items():
        sub='test' if d['split']=='navtest' else 'trainval'
        root=t/'nuplan/dataset/nuplan-v1.1'
        link(Path(d['db']),root/sub/(log+'.db'))
        link(Path(d['db']),root/'splits/all_sensor'/(log+'.db'))
        link(Path(d['sensor']),root/'sensor_blobs'/log)
if __name__=='__main__':main()
