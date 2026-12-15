"""Render scene-aligned trajectory plates for the paper and the HTML casebook."""
import os
from pathlib import Path
import json,sys
import numpy as np
from select_cases import TASK,OLD,load_router_ranks
from common import inputs,read
os.environ.setdefault('MPLCONFIGDIR',str(TASK/'mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'pdf.fonttype':42,'svg.fonttype':'none'})
OUT=TASK/'plates';OUT.mkdir(exist_ok=True)
DATA=read(TASK/'cases.json')
RANKS=load_router_ranks()
COL=['#007568','#b03839','#8050a0','#be6b00']
DASH=['-','--','-.',':']
MARK=['o','s','^','D']
INK='#192c3c'
_,fb,meta,_,_,ev=inputs()
plans=np.load(fb['arrays']['trajectories'],mmap_mode='r')
def oid(k):return 'Base' if k==0 else f'O{k:02d}'
def name(k):return oid(k)
def figtext(f,x,y,s,size=7,bold=False,color=INK,ha='left'):
    f.text(x,y,s,fontsize=size,fontweight='bold' if bold else 'normal',color=color,ha=ha,va='center')
def save(f,stem):
    f.savefig(OUT/(stem+'.pdf'),dpi=195,facecolor='white')
    f.savefig(OUT/(stem+'.png'),dpi=175,facecolor='white')
    plt.close(f)
def aspect_limits(points,width,height,pad=1.5):
    p=np.vstack(points);lo=p.min(0)-pad;hi=p.max(0)+pad
    mid=(lo+hi)/2;dx=max(hi[0]-lo[0],(hi[1]-lo[1])*width/height,5.);dy=dx*height/width
    return [mid[0]-dx/2,mid[0]+dx/2,mid[1]-dy/2,mid[1]+dy/2]
def draw_map(ax,scene,limits,actors=True):
    ax.axis(limits);ax.set_aspect('equal',adjustable='box');ax.set_facecolor('#edf0f1')
    def visible(arr):
        return not (arr[:,0].max()<limits[0] or arr[:,0].min()>limits[1] or arr[:,1].max()<limits[2] or arr[:,1].min()>limits[3])
    def poly(points,fill,edge='none',width=.35,z=0):
        pts=np.asarray(points)
        if visible(pts):ax.add_patch(Polygon(pts,closed=True,facecolor=fill,edgecolor=edge,lw=width,zorder=z))
    for layer in ['ROADBLOCK','INTERSECTION','CARPARK_AREA','LANE','LANE_CONNECTOR']:
        for item in scene['polygons']:
            if item['kind'].split('.')[-1]!=layer:continue
            poly(item['exterior'],'#fafbfb','#cdd4d7' if layer.startswith('LANE') else 'none')
            for ring in item.get('holes',[]):poly(ring,'#edf0f1')
    if actors:
        for item in scene['objects_t0']:poly(item['polygon'],'#c0c7cb','#a6b0b6',.3,1)
    ax.set_xticks([]);ax.set_yticks([])
    for sp in ax.spines.values():sp.set_color('#d4d9db');sp.set_linewidth(.5)
def meter(ax,limits):
    dx=limits[1]-limits[0];bar=max(s for s in [.25,.5,1,2,5,10,20,50] if s<=dx*.24)
    bx=limits[0]+dx*.05;by=limits[2]+(limits[3]-limits[2])*.08
    ax.plot([bx,bx+bar],[by,by],lw=1,c='#33424b',zorder=12)
    ax.annotate(f'{bar:g} m',(bx+bar/2,by),xytext=(0,2),textcoords='offset points',fontsize=5,ha='center',color='#33424b',zorder=12)
def tracks(ax,paths,scene,roles,w,h):
    bounds=aspect_limits(paths,w,h,.85);draw_map(ax,scene,bounds)
    for i in reversed(range(len(paths))):
        p=paths[i];j=roles[i]
        ax.plot(*p.T,DASH[j],color=COL[j],lw=[1.35,1.15,1.25,1.45][j],zorder=7+(4-i)*.1)
        ax.plot(*p[-1],marker=MARK[j],mfc='white',mec=COL[j],ms=3.3,mew=.9,zorder=9)
    meter(ax,bounds)
def sample(row,slots=None):
    ss=row['slots'] if slots is None else slots
    a=plans[row['index'],ss,row['noise'],:,:2]
    return np.concatenate([np.zeros((len(ss),1,2)),a],axis=1)
def atlas(rows,stem,identity=False):
    H=1.52*len(rows);W=6.8;f=plt.figure(figsize=(W,H))
    for nr,r in enumerate(rows):
        y=H-(nr+1)*1.52
        def pos(x,dy,w,h):return [x/W,(y+dy)/H,w/W,h/H]
        k=r['operator'];slots=r['slots'];paths=sample(r);roles=[1,2,3] if identity else [0,1,2,3]
        title='Keep Base' if identity else f'{oid(k)}   {r["tags"][0]}'
        figtext(f,.005,(y+1.43)/H,title,8.2,True)
        figtext(f,.993,(y+1.43)/H,f'S{r["noise"]}   |   {r["context"]}   |   {r["speed"]:.1f} m/s   |   '+('unique best' if r['ties']==1 else f'{r["ties"]}-way tie'),6.3,ha='right')
        camera=f.add_axes(pos(0,.32,2.02,1.02));camera.axis('off')
        with Image.open(r['front']) as im:
            im.thumbnail((750,440));camera.imshow(im.convert('RGB'))
        bev=f.add_axes(pos(2.12,.32,2.67,1.02))
        tracks(bev,paths,read(TASK/'geometry'/(r['token']+'.json')),roles,2.67,1.02)
        dx=paths-paths[slots.index(0)]
        # Select the coordinate that best separates the closest pair of time profiles.
        dist=[min(np.max(abs(dx[i,:,axis]-dx[j,:,axis])) for i in range(len(slots)) for j in range(i)) for axis in [0,1]]
        axis=int(np.argmax(dist));ax=f.add_axes(pos(5.23,.54,1.46,.59))
        ax.axhline(0,c='#c6ced2',lw=.5)
        for j in reversed(range(len(slots))):
            v=roles[j];ax.plot(np.arange(9)/2,dx[j,:,axis],DASH[v],color=COL[v],lw=1.05,marker=MARK[v],markevery=[8],ms=2.6)
        ax.set_xticks([0,2,4]);ax.set_xlabel('Time (s)',fontsize=5,labelpad=0)
        ax.set_title('Change from Base (m)\n'+('forward' if axis==0 else 'left'),fontsize=5.8,pad=1.5)
        ax.tick_params(labelsize=5,length=1.4,pad=1);ax.spines[['right','top']].set_visible(False)
        for j,slot in enumerate(slots):
            x=(.025+j*(6.75/len(slots)))/W; v=roles[j]
            figtext(f,x,(y+.22)/H,oid(slot)+'  '+(r['tags'][j] if slot else 'original'),6,True,COL[v])
            figtext(f,x,(y+.10)/H,f'Router rank {RANKS[r["token"]][slot]}/33    ePDMS {r["score"][j]:.1f}',6.1)
        f.add_artist(plt.Line2D([0,1],[y/H,y/H],transform=f.transFigure,c='#cdd5d8',lw=.45))
    save(f,stem)
def cross():
    W,H=6.8,6.65;f=plt.figure(figsize=(W,H))
    for i,group in enumerate(DATA['cross']):
        y=1-(i+1)/6
        for j,r in enumerate(group):
            x=j/3+.006
            figtext(f,x,y+.153,(f'{oid(r["operator"])}   {r["tags"][0]}' if j==0 else f'{r["context"].capitalize()}  ·  {r["speed"]:.1f} m/s'),7.5,j==0)
            w,h=.319,.109
            ax=f.add_axes([x,y+.031,w,h]);tracks(ax,sample(r,[r['operator'],0]),read(TASK/'geometry'/(r['token']+'.json')),[0,1],W*w,H*h)
            d=r['dxy'][0][0 if r['tags'][0] in ['Farther forward','Shorter advance'] else 1];comp='forward' if r['tags'][0] in ['Farther forward','Shorter advance'] else 'left'
            figtext(f,x,y+.016,f'{r["score"][1]:.1f} → {r["score"][0]:.1f}   |   Δ{comp} {d:+.1f} m',6.2)
    save(f,'cross_scene')
def events():
    W,H=6.8,2.95;f=plt.figure(figsize=(W,H));records=[]
    for j,sp in enumerate(DATA['six']):
        row,col=divmod(j,3);x=col/3+.006;y=(1-row)/2
        loc=OLD/'v1/candidates'/sp['token'];d=read(loc/'DETAIL.json');s=read(loc/'SCENE.json');z=np.load(loc/'DATA.npz')
        n=d['case']['noise'];k=sp['operator'];ii=d['case']['index']; assert np.allclose(z['plans'][:2],plans[ii,[0,k],n],atol=1e-6)
        t=s['event_time_s'];at=int(round(t*10));tr=z['simulated_local'][:2];ds=tr[1,at]-tr[0,at]
        corners=[np.array(s['event_ego'][l]) for l in ['Base','Repair']]
        focus=corners+[np.array(o['polygon']) for o in s['event_objects']]
        metric=d['metrics']; ob='collision' if s['event_objects'] else 'road exit'
        delta_progress=metric['Repair']['progress_m']-metric['Base']['progress_m']
        v=np.linalg.norm(tr[:,at]-tr[:,max(0,at-5)],axis=1)/.5
        measure=[f'Left shift at exit: {ds[1]:+.2f} m',f'Route progress: {delta_progress:+.2f} m',f'Right shift at exit: {-ds[1]:.2f} m',f'Approach: {v[0]:.1f} → {v[1]:.1f} m/s',f'Approach: {v[0]:.1f} → {v[1]:.1f} m/s',f'Right shift at contact: {-ds[1]:.2f} m'][j]
        title=['Left bend','Launch','Right bend','Lead vehicle','Crossing bus','Lateral avoidance'][j]
        figtext(f,x,y+.477,f'{sp["code"]}   {oid(k)}   {title}',7.4,True)
        ax=f.add_axes([x,y+.118,.32,.322]);bounds=aspect_limits(focus, W*.32,H*.322,1.2)
        draw_map(ax,s,bounds,actors=False)
        for obj in s['event_objects']:ax.add_patch(Polygon(obj['polygon'],fc='#edb35f',ec='#a96519',lw=.7,alpha=.7,zorder=2))
        for i in [0,1]:
            role=[1,0][i];ax.plot(*tr[i].T,DASH[role],color=COL[role],lw=1.3,zorder=5)
            ax.add_patch(Polygon(corners[i],fc=COL[role]+'19',ec=COL[role],lw=.95,ls=DASH[role],zorder=6))
            ax.scatter(*tr[i,at],s=8,c=COL[role],zorder=7)
        meter(ax,bounds)
        figtext(f,x,y+.087,f'Base {ob} at {t:.1f} s',6.5,True)
        figtext(f,x,y+.043,measure,6.2)
        records.append(dict(code=sp['code'],token=sp['token'],operator=k,noise=n,event=t,kind=ob,move=ds.tolist(),progress=delta_progress,speeds=v.tolist(),scores=[metric[l]['score'] for l in ['Base','Repair']],repaired_NC=metric['Repair']['components']['no_at_fault_collisions'],repaired_DAC=metric['Repair']['components']['drivable_area_compliance'],measure=measure,verified_replay= str(loc/'DETAIL.json')))
    save(f,'critical_events');(TASK/'events.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    for i in range(0,32,4):atlas(DATA['bank'][i:i+4],f'bank_{i//4+1:02d}')
    atlas(DATA['identity'],'identity',True);cross();events()

