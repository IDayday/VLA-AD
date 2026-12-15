"""Re-examine uncertain approximate scores with a shared native token trie, then official replay."""
import json,math,time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from state import DATA,WORK3,SEEDS,case,read,write,submit,exclusive
from reference_feedback import reference_for
from screen_search import key,acceptance_state,submitted,fixed

@lru_cache(maxsize=80)
def target(t):
    g=read(DATA/'reference-tests'/f'{t}.json')
    if g.get('status')!='validated':return None
    e=read(WORK3/'evidence'/t/'ready.json'); lab,ref=reference_for(e);z=g['closest_tested_passing']
    plans=e['trajectories'] if g['parent']=='original' else read(Path(g['parent'])/'inference.json')['runs']
    scores=e['scores'] if g['parent']=='original' else read(Path(g['parent'])/'decision.json')['scores']
    out={}
    for k in scores:
        start=np.asarray(plans[k]['submitted_trajectory']); dst=np.asarray(ref['submitted'])
        along=np.column_stack((np.cos(start[:,2]),np.sin(start[:,2])));left=np.column_stack((-along[:,1],along[:,0]))
        residual=dst[:,:2]-start[:,:2]
        xy=start[:,:2]+z['longitudinal_fraction']*(residual*along).sum(1)[:,None]*along+z['lateral_and_yaw_fraction']*(residual*left).sum(1)[:,None]*left
        dyaw=(dst[:,2]-start[:,2]+np.pi)%(2*np.pi)-np.pi
        out[k]=(xy,start[:,2]+z['lateral_and_yaw_fraction']*dyaw,1 if scores[k]['score']<.7 else .25)
    return out

def geom_error(t,plans):
    values=target(t)
    if values is None:return 1e5
    tot=0.;w=0.
    for k,(xy,yaw,weight) in values.items():
        u=np.asarray(plans[k]);err=np.linalg.norm(xy-u[:,:2],axis=1)
        angular=np.abs((u[:,2]-yaw+np.pi)%(2*np.pi)-np.pi)
        tot+=weight*float(np.mean(err+1.5*angular));w+=weight
    return tot/w

def source_valid(cfg):
    t=cfg['token']; is_sequence='sequence_sha' in cfg
    p=DATA/('sequences' if is_sequence else 'cards')/f'{t}.json'; spec=read(p)
    fresh=key(json.dumps(spec,ensure_ascii=False,sort_keys=True))==cfg['sequence_sha'] if is_sequence else spec['fact']==cfg['fact']
    return fresh,spec,p

def promote(folder,done):
    final=folder/'promotion.json'
    if final.exists():return
    batch=read(folder/'batch.json');t=batch['token'];scores=read(folder/'screen-scores.json')['results']
    fresh,src,source=source_valid(read(Path(batch['source'])/'batch.json'));eligible=[];requests=[]
    if fresh and t not in done:
        used=submitted(t)
        for o in batch['options']:
            k=o['key']
            if o['text'] in used or not scores[k]['accepted']:continue
            if 'action' in o and o['action'] not in src['actions']:continue
            eligible.append(o)
        orig=read(WORK3/'evidence'/t/'ready.json')['reasoning']
        eligible.sort(key=lambda o:(abs(len(o['text'].split())-len(orig.split())),-scores[o['key']]['mean']))
        for o in eligible[:3]:
            p=DATA/'refine-proposals'/t/f'{o["key"]}.json'
            write(p,dict(token=t,text=o['text'],parent=str(folder),evidence=src['evidence'],method='native_tree_ranked',
                         strategy='以原生位置逐 token 搜查、独立三噪声轨迹筛选通过，使用未修改的原入口重新正式验收。',construction=o['construction']))
            try:requests.append(submit(t,p))
            except ValueError as exc:
                if 'duplicate' not in str(exc) and 'target reached' not in str(exc):raise
    write(final,{'official_requests':requests,'numerical_hits':sum(r['accepted'] for r in scores.values())})
def main():
    root=DATA/'screen/refine';root.mkdir(parents=True,exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,_=acceptance_state()
        for s in root.glob('*/*/screen-scores.json'):promote(s.parent,done)
        queued=len(list((DATA/'screen-incoming').glob('refine-*.json')))
        if queued<4:
            sources=[]
            for kind in ('search','sequence'):
                for p in (DATA/'screen'/kind).glob('*/*/promotion.json'):
                    src=p.parent;t=src.parent.name
                    if t in done or (src/'refine-index.json').exists():continue
                    guide=DATA/'reference-tests'/f'{t}.json'
                    if not guide.exists():continue
                    g=read(guide).get('closest_tested_passing',{})
                    amp=g.get('mean_xy_displacement_m',10.)
                    sources.append((len(list((root/t).glob('*/batch.json'))),amp,str(src),t))
            for _,amp,srcstr,t in sorted(sources):
                if queued>=7:break
                src=Path(srcstr);b=fixed(src/'batch.json');fresh,meta,_=source_valid(b)
                if not fresh:write(src/'refine-index.json',{'status':'superseded'});continue
                fast=fixed(src/'screen-scores.json')['results'];traj=fixed(src/'screen-actions.json')['runs']
                prior=submitted(t);seen={o['text'] for p in (root/t).glob('*/batch.json') for o in fixed(p)['options']}
                scored=[]
                for o in b['options']:
                    k=o['key'];v=fast[k]
                    if o['text'] in prior|seen or ('action' in o and o['action'] not in meta['actions']):continue
                    # Certified close repairs justify also testing options the approximate bfloat16 path missed.
                    if amp>.20 and v['above70']==0 and v['mean']<.50:continue
                    scored.append((not v['safe'],geom_error(t,traj[k]),-v['above70'],-v['mean'],k,o))
                scored.sort(key=lambda x:x[:-1])
                opts=[row[-1] for row in scored[:(12 if amp<.16 else 7)]]
                if not opts:write(src/'refine-index.json',{'status':'no_new_options'});continue
                code=key(srcstr);dst=root/t/code
                write(dst/'batch.json',{'token':t,'source':srcstr,'options':opts})
                (dst/'native-tree').touch();write(DATA/'screen-incoming'/f'refine-{time.time_ns()}-{t}-{code}.json',str(dst))
                write(src/'refine-index.json',{'status':'requested','path':str(dst)});queued+=1
        time.sleep(12)
if __name__=='__main__':
    with exclusive(DATA/'refine-search.lock',wait=True):main()
