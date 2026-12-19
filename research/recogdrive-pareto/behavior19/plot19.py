"""Locally render the actual executed rear-axle traces. No maps or scene keys in the public archive."""
from planner19 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from collections import defaultdict
def choose():
    d=[]
    for f in sorted((HERE19/'hold3').glob('*.json.gz')):
        a=json.loads(gzip.decompress(report.read(f)))
        modes=set(l['mode']for l in a['labels'])
        d.append((a,modes))
    return [next(r for r,m in d if {'stay','change_right','change_left'}<=m and not any(t.startswith('return') for t in m)),
        max([r for r,m in d if 'stay'in m and any(t.startswith('return_')for t in m)],key=lambda r:len(set(l['mode'] for l in r['labels']))),
        next(r for r,m in d if r['row']==next(a['row']for a in map(json.loads,open(HERE19/'hold3_actors.jsonl')) if a.get('combined',{}).get('moving_pass') and a['combined']['same_car_follow_or_pass']))]
def draw():
    load19()
    fig,axs=plt.subplots(3,1,figsize=(11,9.5),layout='constrained')
    colors=['#186e65','#2e66c0','#9745a7','#da6326']
    words=['Keep lane','Left','Right','Out and back']
    actors={a['row']:a for a in map(json.loads,open(HERE19/'hold3_actors.jsonl'))}
    for i,(ax,a)in enumerate(zip(axs,choose())):
        x=scene(a['row']);r=corridor(x)
        h=x.o[2];rot=np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])
        local=lambda p:(p-x.o[:2])@rot
        rows=load_old(a['row'])+a['labels'];p=np.array([q['plan']for q in rows],'f')
        ex=sim(x.c,p);cand=defaultdict(list)
        for j,q in enumerate(a['labels']):
            typ=q['mode'];code={'stay':0,'change_left':1,'change_right':2,'return_left':3,'return_right':3}.get(typ)
            if code is not None and (i==0 or code==0 or code==3 or typ.replace('change','return') in {k['mode'] for k in a['labels']}):cand[code].append((q['gap'],j+len(rows)-len(a['labels'])))
        hit=[]
        if i==2:
            rr=actors[a['row']]['labels'];off=len(rows)-len(a['labels'])
            first=next(u for u in rr if u['pass_lead'])
            second=next(u for u in rr if set(u['behind_lead'])&set(first['pass_lead']))
            cand=defaultdict(list)
            for u in [first,second]:
                k=u['idx']+(0 if u['old']else off)
                cand[1 if u==first else 0].append((0,k))
            tag=first['pass_lead'][0]
            for t in (0,20,40):
                ob=x.c.observation[t];actor=next((obj for key,obj in zip(ob.tokens,ob._geometries) if key==tag),None)
                if actor is not None:hit.append((t,actor))
        end=[];ys=[]
        for k in [r.j,*r.adj]:
            for poly in sh.get_parts(r.m.poly[k]):
                if poly.geom_type=='Polygon':
                    xy=local(sh.get_coordinates(poly.exterior));ax.fill(*xy.T,color='#edf2f4',zorder=0)
            path=local(sh.get_coordinates(r.m.line[r.m.info[k,0]]));ax.plot(*path.T,'--',c='#b5c0c5',lw=.8,zorder=1)
        for adj in r.adj.values():
            path=local(sh.get_coordinates(adj.wall));ax.plot(*path.T,':',c='#7f8f9b',lw=1.3,zorder=1)
        for t,actor in hit:
            path=local(sh.get_coordinates(actor));ax.fill(*path.T,color='#df8034',alpha=.15+t*.008,zorder=2)
        for code in sorted(cand):
            idx=max(cand[code])[1];xy=local(ex[idx,:,:2])
            label=words[code] if i!=2 else ('Remain behind'if code==0 else 'Pass')
            ax.plot(*xy.T,lw=2,color=colors[code],label=label,zorder=5)
            ax.scatter(*xy[10::10].T,s=19,color=colors[code],edgecolors='white',linewidths=.55,zorder=7)
            end.append(max(xy[:,0]));ys.extend(xy[:,1])
        ax.plot(0,0,'ko',ms=4,zorder=9)
        ax.set_xlim(-1.5,max(end)+2);ax.set_ylim(min(-4,min(ys)-1.5),max(4,max(ys)+1.5));ax.set_aspect('equal',adjustable='box')
        ax.spines[['top','right']].set_visible(False);ax.set_ylabel('Left (m)')
        ax.tick_params(colors='#415667',labelsize=8)
        ax.set_title(['A    Same start, three terminal lanes','B    Temporary use of an adjacent lane','C    Same moving vehicle, two outcomes'][i],loc='left',fontsize=11,pad=10)
        ax.legend(ncols=4,frameon=False,loc='lower right',bbox_to_anchor=(1.01,1.),fontsize=8,handlelength=1.5,borderpad=.12)
        print(i,a['row'],list(cand),len(hit),flush=True)
    axs[-1].set_xlabel('Forward (m)');fig.savefig('NavTrain-behavior19.png',dpi=170)
if __name__=='__main__':draw()
