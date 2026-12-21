"""Read current and past measurements in manifest order, preserving actual gaps."""
import os,sys,pickle,multiprocessing as mp,numpy as np
from pathlib import Path
sys.path.insert(0,os.environ['J'])
import pack26 as p
root=Path(os.environ['IMAGES']).resolve()
base=Path(os.environ['OUT'])
tiers=sys.argv[1:]
data={t:p.manifest_rows((base/'dev.npz' if t=='dev' else base/t/'manifest.npz')) for t in tiers}
wanted=set().union(*(set(tokens) for _,tokens in data.values()))
def readlog(f):
    with f.open('rb') as stream: frames=pickle.load(stream)
    records=[]
    for idx,fr in enumerate(frames):
        if fr['token'] not in wanted: continue
        assert idx>=3
        seq=frames[idx-3:idx+1]
        ts=np.array([x['timestamp'] for x in seq])
        gaps=np.diff(ts)/1e6
        assert (abs(gaps-.5)<.05).all() or (((abs(gaps-.5)<.05)|(abs(gaps-1)<.05)).all() and sum(gaps>.75)==1)
        for x,y,g in zip(seq,seq[1:],gaps):
            linked=(x['sample_next']==y['token'] and y['sample_prev']==x['token'])
            assert linked==(g<.75)
        # Check all other official invariants; use the real timestamps in the final pose.
        tmp=[dict(r,timestamp=i*500000) for i,r in enumerate(seq)]
        names,pose=p.history(tmp,3,True,1e6)
        pose[:4,3]=(ts-ts[-1])/1e6
        assert (np.diff(pose[:4,3])>0).all()
        for name in names:
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            assert (root/name).is_file(),name
        records.append((fr['token'],names,pose))
    return records
def main():
    found={}
    with mp.Pool(10) as w:
        for i,items in enumerate(w.imap_unordered(readlog,sorted(Path(os.environ['LOGS']).glob('*.pkl')))):
            for key,names,pose in items:
                assert key not in found
                found[key]=names,pose
            if i%100==0:print(i,len(found),flush=True)
    assert len(found)==len(wanted)
    for t,(rows,tokens) in data.items():
        paths={}; poses=[]; slots=[]
        for token in tokens:
            names,pose=found[token]
            poses.append(pose);slots.append([paths.setdefault(name,len(paths)) for name in names])
        poses=np.array(poses,np.float32)
        dest=(base/'dev-vision' if t=='dev' else base/t/'vision'); dest.mkdir(exist_ok=True)
        with (dest/'index.npz').open('xb') as f:
            np.savez(f,row=rows,token=tokens,pose=poses,slots=np.array(slots,np.int64),paths=np.array(list(paths)),image_root=str(root))
        print(t,len(rows),len(paths),np.unique(np.round(poses[:,0,3],1),return_counts=True))
if __name__=='__main__':main()
