"""Make contact sheets for actual VACE renders and plot the expert trajectories."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from camera import HEIGHT, HISTORY_INDICES, WIDTH, input_rgb
from geometry import TASK, VIDEO_TIME, VIEWS, Scene, actor_pose, ego_rectangle, rectangle
from package_edge import SLOTS, telephoto


REVIEW=TASK/'work/visual-review'
SEEDS=(42,1211,2026,8191,711)


def render_path(key, seed):
    base=TASK/'data/vace' if seed==42 else TASK/'data/vace-alternatives'/str(seed)
    return base/key


def crop_actor(image, boxes):
    valid=[x for x in boxes if x[2]>x[0]]
    x0,y0=np.min([b[:2] for b in valid],axis=0)
    x1,y1=np.max([b[2:] for b in valid],axis=0)
    inset=max(22, round(.22*max(x1-x0,y1-y0)))
    crop=(max(0,x0-inset),max(0,y0-inset),min(WIDTH,x1+inset),min(HEIGHT,y1+inset))
    image=image.crop(crop)
    image.thumbnail((224,154), Image.Resampling.LANCZOS)
    size=min(224/image.width,154/image.height)
    return image.resize((round(image.width*size),round(image.height*size)),Image.Resampling.LANCZOS)


def compare_seeds(kind, cam, meta):
    key=f'{kind}-{cam}'
    if not any(a['frames'] for a in meta['actors']):
        return
    available=[seed for seed in SEEDS if render_path(key,seed).with_suffix('.json').exists()]
    if not available:
        return
    indices=[i for i in HISTORY_INDICES if any(a[i][2]>a[i][0] for a in meta['projection_xyxy'])]
    if not indices:
        indices=[i for i in range(56,-1,-1) if any(a[i][2]>a[i][0] for a in meta['projection_xyxy'])][:4][::-1]
    w,h=244,186
    board=Image.new('RGB',(w*(len(available)+1),h*len(indices)), '#11212b')
    draw=ImageDraw.Draw(board)
    for j,index in enumerate(indices):
        boxes=[a[index] for a in meta['projection_xyxy']]
        originals=crop_actor(input_rgb(meta['files'][index]),boxes)
        draw.text((10,j*h+7),f'{VIDEO_TIME[index]:+.2f}s / source',fill='white')
        board.paste(originals,((w-originals.width)//2,j*h+24))
        for k,seed in enumerate(available,1):
            with Image.open(render_path(key,seed)/f'{index:02d}.png') as im:
                selected=crop_actor(im.convert('RGB'),boxes)
            draw.text((k*w+10,j*h+7),f'{key} / seed {seed}',fill='white')
            board.paste(selected,(k*w+(w-selected.width)//2,j*h+24))
    board.save(REVIEW/f'{key}-seeds.jpg',quality=92)


def all_slots(kind, cameras, seeds, output):
    w,h=416,240
    board=Image.new('RGB',(w*3,(h+25)*2),'#11212b')
    draw=ImageDraw.Draw(board)
    for j,(name, slot, cam) in enumerate(SLOTS):
        meta=cameras[cam]
        key=f'{kind}-{cam}'
        image=input_rgb(meta['files'][56])
        if any(a['frames'] for a in meta['actors']):
            with Image.open(render_path(key,seeds.get(key,42))/'56.png') as im:
                image=im.convert('RGB')
        if slot==6:
            image=telephoto(image,meta['k'])
        x,y=(j%3)*w,(j//3)*(h+25)
        draw.text((x+10,y+7),f'{name} / {cam} / t0',fill='white')
        board.paste(image.resize((w,h),Image.Resampling.LANCZOS),(x,y+25))
    board.save(output/f'{kind}-six-views.jpg',quality=91)


def plot_paths(cases, output):
    sys.path.append(str(TASK/'work/runtime/plot'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from shapely.geometry import LineString

    fig, axes=plt.subplots(3,2,figsize=(12,8),layout='constrained',width_ratios=[1.7,1])
    for case,(top,speed) in zip(cases,axes,strict=True):
        scene=Scene(case['log'],case['index'])
        t=np.asarray(case['pose_time_s'])
        plan=np.asarray(case['poses_local']); raw=np.asarray(case['original_poses_local'])
        xlim=max(raw[-1,0],plan[-1,0],max(s['x'] for s in case['actors'])+5)
        window=LineString(scene.world_xy([[0,0],[xlim,0]])).buffer(7)
        lane=scene.road.drivable(window).intersection(window)
        for piece in lane.geoms if hasattr(lane,'geoms') else [lane]:
            if hasattr(piece,'exterior'):
                edge=scene.local_xy(piece.exterior.coords)
                top.fill(edge[:,0],edge[:,1],color='#eff2f4',zorder=0)
        top.plot(raw[:,0],raw[:,1],'--',color='#7994a3',linewidth=1.6,label='Recorded ego')
        top.plot(plan[:,0],plan[:,1],color='#05766e',linewidth=2.5,label='Expert ego')
        for k in [0,20,40,64]:
            box=np.asarray(ego_rectangle(*plan[k]).exterior.coords)
            top.plot(box[:,0],box[:,1],color='#05766e',linewidth=.75,alpha=.55)
        for spec in case['actors']:
            xy=actor_pose(spec,t)
            top.plot(xy[:,0],xy[:,1],color='#d7663b',linewidth=2,alpha=.85)
            for k in ([0] if spec['motion']=='static' else [0,24,48]):
                x,y,yaw=xy[k]
                poly=np.asarray(rectangle([x,y],*spec['size'][:2],yaw).exterior.coords)
                top.fill(poly[:,0],poly[:,1],color='#d7663b',alpha=.6)
        top.set(xlim=(-2,xlim+4),ylim=(-7,7),ylabel='Lateral (m)',title=f"{case['event']['kind']} — ego-local geometry")
        top.set_aspect('equal',adjustable='box');top.legend(loc='upper right',fontsize=8)
        speed.plot(t,np.linalg.norm(np.gradient(raw[:,:2],t,axis=0),axis=1),'--',color='#7994a3')
        speed.plot(t,np.linalg.norm(np.gradient(plan[:,:2],t,axis=0),axis=1),color='#05766e',linewidth=2.4)
        speed.set(xlabel='Seconds after decision',ylabel='Speed (m/s)',ylim=(0,None),xlim=(0,6.4))
        speed.grid(alpha=.18)
    fig.savefig(output/'expert-trajectories.png',dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=REVIEW)
    parser.add_argument('--geometry-only',action='store_true')
    parser.add_argument('--final',action='store_true')
    args=parser.parse_args()
    cases=json.loads((TASK/'inputs/scenes.json').read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    REVIEW.mkdir(parents=True,exist_ok=True)
    plot_paths(cases,args.output)
    if args.geometry_only:
        return
    path=TASK/'inputs/vace-selection.json'
    seeds=json.loads(path.read_text()) if path.exists() else {}
    for case in cases:
        kind=case['event']['kind']
        root=TASK/'data/scene'/kind
        cameras={cam:json.loads((root/f'{cam}.json').read_text()) for cam in VIEWS}
        for cam,meta in cameras.items():
            compare_seeds(kind,cam,meta)
        if args.final:
            all_slots(kind,cameras,seeds,args.output)


if __name__=='__main__':
    main()
