"""Check feature tracks against projected displacement and match physical no-U-turn signs."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import median
import argparse
import time
import cv2
import numpy as np
from PIL import Image

from cohort import TASK,WORK,REC,TIMES,read,lines,save,progress,digest

cv2.setNumThreads(1)
ROOT=TASK/read(REC/'freeze.json')['source']/'quality'
REFERENCE=cv2.imread(str(TASK/'inputs/references/no_u_turn.png'))


def symbol(image):
    blue,green,red=cv2.split(image.astype(np.float32))
    chroma=red-np.maximum(blue,green)
    mask=(chroma>np.maximum(14,red*.12))&(red>48)
    iy,ix=np.where(mask)
    if len(ix)<22:
        return None
    x,y=np.percentile(ix,[1,99]).astype(int)
    t,b=np.percentile(iy,[1,99]).astype(int)
    if min(y-x,b-t)<10 or not .45<(y-x)/(b-t)<1.4:
        return None
    standardized=cv2.resize(image[t:b+1,x:y+1],(40,40),interpolation=cv2.INTER_LINEAR)
    blue,green,red=cv2.split(standardized.astype(np.float32))
    return (red-np.maximum(blue,green),cv2.cvtColor(standardized,cv2.COLOR_BGR2GRAY).astype(np.float32))


TEMPLATE=symbol(REFERENCE)


def correlation(a,b):
    return float(((a-a.mean())*(b-b.mean())).mean()/max(a.std()*b.std(),1e-4))


def sign_score(image,box,change):
    x,y,u,v=box
    patch=image[y:v,x:u]
    pair=symbol(patch[:round(.64*len(patch))])
    if pair is None:
        return [0.,0.,0.]
    # Demand a recognizable dark arrow inside a matching red slash, plus a narrow support.
    red,gray=pair
    base=change[int(.75*len(patch)):]
    width=base.mean(1)
    post=float(((width>.04)&(width<.57)).mean())
    return [round(correlation(red,TEMPLATE[0]),3),round(correlation(gray,TEMPLATE[1]),3),round(post,3)]


def flow(prev,curr):
    a,mask,box=prev
    b,mask2,box2=curr
    x,y,u,v=box
    l,t,r,d=box2
    left,top=max(0,min(x,l)-24),max(0,min(y,t)-24)
    right,bottom=min(832,max(u,r)+24),min(480,max(v,d)+24)
    c0=a[top:bottom,left:right]
    c1=b[top:bottom,left:right]
    focus=np.zeros(c0.shape,np.uint8)
    focus[y-top:v-top,x-left:u-left]=mask
    corners=cv2.goodFeaturesToTrack(c0,40,.012,3,mask=focus,blockSize=3)
    if corners is None or len(corners)<4:
        return None
    orig=np.array([x-left,y-top],np.float32)
    end=np.array([l-left,t-top],np.float32)
    extent=np.array([r-l,d-t],np.float32)
    target=(corners-orig)/np.array([u-x,v-y],np.float32)*extent+end
    args=dict(winSize=(13,13),maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    points,ok,_=cv2.calcOpticalFlowPyrLK(c0,c1,corners,target.copy(),**args)
    back,ok2,_=cv2.calcOpticalFlowPyrLK(c1,c0,points,corners.copy(),**args)
    delta=np.linalg.norm(back-corners,axis=-1)
    valid=(ok>0)&(ok2>0)&(delta<1.7)
    if valid.sum()<4:
        return None
    local=(points-end).round().astype(int)
    px,py=local[...,0],local[...,1]
    inside=(px>=0)&(py>=0)&(px<r-l)&(py<d-t)
    matched=inside & (mask2[py.clip(0,d-t-1),px.clip(0,r-l-1)]>0)
    errors=np.linalg.norm((points-target)/extent,axis=-1)
    return dict(tracked=int(valid.sum()),in_target=round(float(matched[valid].mean()),3),
                error=round(float(np.median(errors[valid])),4))


def check(row):
    sid=row['sample_id']
    meta=read(WORK/'pixels'/sid/'metrics.json')
    images={}
    signs=[]
    actors=[]
    for a in meta['actors']:
        seq=defaultdict(list)
        for e in a['evidence']:
            if e['independent']<.65:
                continue
            cam,frame=e['camera'],e['t']
            if (cam,frame) not in images:
                src=read(TASK/'data/staged'/sid/(cam+'.json'))['files'][frame]
                with Image.open(src) as im:
                    raw=np.asarray(im.convert('RGB').resize((832,480),Image.Resampling.BICUBIC))
                file=ROOT/row['shard']/'train/index/pixels'/sid/f'{cam}-{TIMES.index(frame)}.png'
                edited=cv2.imread(str(file))
                gray=cv2.cvtColor(edited,cv2.COLOR_BGR2GRAY)
                diff=cv2.absdiff(edited,cv2.cvtColor(raw,cv2.COLOR_RGB2BGR)).max(2)>22
                images[cam,frame]=(edited,gray,diff)
            edited,gray,diff=images[cam,frame]
            x,y,u,v=e['box']
            changed=diff[y:v,x:u].astype(np.uint8)
            if row['category']=='V-8':
                signs.append(dict(frame=frame,camera=cam,score=sign_score(edited,e['box'],changed)))
            seq[cam].append((frame,(gray,changed,e['box'])))
        pairs=[]
        for camera,times in seq.items():
            for (t1,p),(t2,q) in zip(times,times[1:]):
                if t2-t1!=4:
                    continue
                score=flow(p,q)
                if score is not None:
                    pairs.append(dict(camera=camera,frame=t1,**score))
        actors.append(dict(track=a['track'],pairs=pairs))
    return dict(sample_id=sid,actors=actors,signs=signs)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    rows=lines(WORK/'cohort.jsonl')
    if args.pilot:
        rows=[r for r in rows if r['split']=='calibration']
    start=time.monotonic()
    results=[]
    progress(0,len(rows),'tracks')
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for r in workers.map(check,rows):
            results.append(r)
            if len(results)%128==0:
                progress(len(results),len(rows),'tracks')
    name='track-pilot' if args.pilot else 'tracks'
    file=WORK/(name+'.jsonl')
    save(file,results)
    save(REC/(name+'.json'),dict(n=len(rows),seconds=time.monotonic()-start,
            sha256=digest(file),workers=args.workers))
    progress(len(rows),len(rows),'tracks')


if __name__=='__main__':
    main()
