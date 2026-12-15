"""Measure only the nCoC exposures. No use of future frames or VACE source crops as outputs."""
import argparse
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageOps
from cohort import WORK, TASK, TIMES, REC, read, lines, digest, save, progress

cv2.setNumThreads(1)
ROOT = TASK/read(REC/'freeze.json')['source']/'quality'
OUT = WORK/'pixels'
GRAY = (99,99,99)


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def tile(frame, boxes, w, h, scale=1.45):
    good = [b for b in boxes if area(b)]
    if not good:
        return Image.new('RGB',(w,h),GRAY)
    x,y = np.min(good,axis=0)[:2]
    x1,y1 = np.max(good,axis=0)[2:]
    size = max(44/w,scale*(x1-x)/w,scale*(y1-y)/h)
    dx,dy = min(832,round(size*w)),min(480,round(size*h))
    left = max(0,min(832-dx,(x1+x-dx)//2))
    top = max(0,min(480-dy,(y1+y-dy)//2))
    return ImageOps.pad(frame.crop((left,top,left+dx,top+dy)),(w,h),color=GRAY)


def signal(src, dst, boxes, j):
    x,y,u,v = boxes[j]
    eligible = np.ones((v-y,u-x),bool)
    for k,(a,b,c,d) in enumerate(boxes):
        if k!=j and max(a,x)<min(u,c) and max(b,y)<min(v,d):
            eligible[max(0,b-y):d-y,max(0,a-x):c-x] = False
    delta = cv2.absdiff(np.asarray(src.crop((x,y,u,v))),np.asarray(dst.crop((x,y,u,v))))
    changed = (delta.max(axis=2)>22) & eligible
    count = int(changed.sum())
    dy,dx = np.where(changed)
    return dict(area=area(boxes[j]), independent=round(float(eligible.mean()),4),
                fraction=round(count/max(1,int(eligible.sum())),4),
                bottom=round(float(changed[int((v-y)*.7):].mean()),4),
                center=[round(float(dx.mean()/(u-x)),3),round(float(dy.mean()/(v-y)),3)] if count else None)


def extract(row):
    sid = row['sample_id']
    folder = OUT/sid
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/'metrics.json'
    if dest.exists() and (folder/'board.jpg').exists() and (folder/'crops.npz').exists():
        return read(dest)
    seq = defaultdict(list)
    views = {}
    order = []
    for cam in row['cameras']:
        meta = read(TASK/'data/staged'/sid/(cam+'.json'))
        frames = {}
        size = 0
        for i,t in enumerate(TIMES):
            boxes = [track[t] for track in meta['projection_xyxy']]
            if max(map(area,boxes)) < 64:
                continue
            with Image.open(meta['files'][t]) as raw:
                src = raw.convert('RGB').resize((832,480),Image.Resampling.BICUBIC)
            path = ROOT/row['shard']/'train/index/pixels'/sid/f'{cam}-{i}.png'
            with Image.open(path) as im:
                dst = im.convert('RGB')
            frames[t] = (boxes,src,dst)
            size += sum(map(area,boxes))
            for j,box in enumerate(boxes):
                if area(box)>=160:
                    seq[j].append(dict(camera=cam,t=t,box=box,**signal(src,dst,boxes,j)))
        if frames:
            views[cam] = frames
            order.append((size,cam))
    cams = [cam for _,cam in sorted(order, reverse=True)]
    board = Image.new('RGB',(896,704+160*(len(cams)-1)),GRAY)
    for m,cam in enumerate(cams):
        frames = views[cam]
        for t,(boxes,src,dst) in frames.items():
            x = 224*TIMES.index(t)
            if m==0:
                board.paste(tile(src,boxes,224,160),(x,0))
            board.paste(tile(dst,boxes,224,160),(x,160*(1+m)))
        if m<=1:
            board.paste(frames[max(frames)][2].resize((448,256)), (448*m,160*(1+len(cams))))
    if len(cams)==1:
        f = views[cams[0]]
        board.paste(f[max(f)][1].resize((448,256)),(448,320))
    patches,info = [],[]
    for j,actor in enumerate(row['actors']):
        valid = sorted(seq[j],key=lambda r:(r['t'],-r['area']*r['independent']))
        assert len({x['t'] for x in valid})>=2
        best = {}
        for x in valid:
            best.setdefault(x['t'],x)
        for entry in valid:
            t = entry['t']
            _,src,dst = views[entry['camera']][t]
            box = [entry['box']]
            entry['primary'] = best[t] is entry
            entry['crop'] = len(patches)
            for image,scale in [(src,1.35),(dst,1.35),(dst,2.2)]:
                patches.append(np.asarray(tile(image,box,160,160,scale)))
        info.append(dict(track=actor['track'], evidence=valid))
    for i,t in enumerate(TIMES):
        for cam in cams:
            if t in views[cam]:
                boxes,_,dst=views[cam][t]
                board.paste(tile(dst,boxes,224,128,2.8),(224*i,board.height-128))
                break
    board.save(folder/'board.jpg',quality=94,subsampling=0)
    np.savez(folder/'crops.npz', crops=np.stack(patches))
    result=dict(sample_id=sid,cameras=cams,actors=info)
    save(dest,result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    start=time.monotonic()
    assert digest(WORK/'cohort.jsonl')==read(REC/'freeze.json')['sha256']
    cohort=lines(WORK/'cohort.jsonl')[:args.limit]
    results=[]
    progress(0,len(cohort),'history')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(extract,cohort):
            results.append(r)
            if len(results)%64==0:
                progress(len(results),len(cohort),'history')
    assert [r['sample_id'] for r in results]==[r['sample_id'] for r in cohort]
    name='pixel-pilot' if args.limit else 'pixels'
    save(WORK/(name+'.jsonl'),results)
    save(REC/(name+'.json'),dict(n=len(results),seconds=time.monotonic()-start,workers=args.workers,
                                 pid=os.getpid(),sha256=digest(WORK/(name+'.jsonl'))))
    progress(len(results),len(cohort),'history')


if __name__=='__main__':
    main()
