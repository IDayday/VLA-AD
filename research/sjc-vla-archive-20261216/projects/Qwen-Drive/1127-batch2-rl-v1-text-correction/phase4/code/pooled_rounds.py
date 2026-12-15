"""Adapt a joint, three-noise text search to the measured separating normals of the original collisions."""
from collections import Counter
from pathlib import Path
import math,pickle,re,time
import numpy as np
from sklearn.preprocessing import normalize
from state import DATA,WORK3,read,write,submit,exclusive,current_requests,immutable_request
from screen_search import acceptance_state,key,fixed
from pooled_motion import words,FLOOR
from pooled_search import alternatives
from grounded_context import choices as context_options
from sequence_search import sentences
from idiom_search import choose as native_wording
from style_screen import variants

def timed(t,g):
    w=np.zeros((4,4));i=min(4,max(0,float(t)))
    j=int(i)
    if j>0:w[j-1]+=np.array(g)*(1-(i-j))
    if j<4:w[j]+=np.array(g)*(i-j)
    return w.flatten()

def constraints(t,z,use_active_parent=False):
    ws=[];origins=[];uncertainty=[];why=[]
    tf=DATA/'ttc-gradients'/f'{t}.json'
    active=DATA/'ttc-active-parent'/f'{t}.json'
    use_active=use_active_parent and active.exists() and fixed(active).get('status')=='measured'
    if use_active:
        for k,trace in fixed(active)['by_seed'].items():
            anchor=np.asarray(trace['actual_delta_at_1_2_3_4s']).flatten()
            for item in trace['events']:
                if item['time_s']<.4:continue
                w=timed(item['time_s'],item['gradient_forward_left_speed_yaw'])
                ws.append(w);origins.append(item['gap_m']-w@anchor)
                uncertainty.append(max(.025,-item['gap_m']*.4));why.append(['TTC_replayed_parent',k,item['actor'],item['time_s']])
    elif tf.exists():
        for k,events in fixed(tf).get('by_seed',{}).items():
            for item in events:
                if item['time_s']<.4:continue
                w=timed(item['time_s'],item['gradient_forward_left_speed_yaw'])
                ws.append(w);origins.append(item['gap_m']);uncertainty.append(max(.025,-item['gap_m']*.4));why.append(['TTC',k,item['actor'],item['time_s']])
    df=DATA/'exact-boundaries'/f'{t}.json'
    if df.exists() and fixed(df)['status']=='evaluated':
        d=fixed(df);parent=d['closest'][0]
        y=z['rows'].get(parent['text'],{}).get('y')
        if y is None:parent=d['baseline'];y=np.zeros((4,4))
        for k,b in parent['by_seed'].items():
            if b.get('depth_m',0)<=0 or b['worst_s']<.4:continue
            f,l=b['required_forward_left_m'];size=math.hypot(f,l)
            if size<1e-7:continue
            f/=size;l/=size
            lever=3.7 if b['corner'].startswith('front') else -1.
            side=1.03 if b['corner'].endswith('left') else -1.03
            w=timed(b['worst_s'],[f,l,0.,-side*f+lever*l])
            ws.append(w);origins.append(-b['depth_m']-w@np.asarray(y).flatten())
            uncertainty.append(max(.012,b['depth_m']*.45));why.append(['DAC',k,b['corner'],b['worst_s']])
    if not ws:return None
    return np.asarray(ws),np.asarray(origins),np.asarray(uncertainty),why

def bank(t):
    pool=alternatives(t);sf=DATA/'sequences'/f'{t}.json'
    if sf.exists():
        s=read(sf)
        for o in sentences(s)+context_options(t,s):
            txt=o['text']
            if len(txt.split())<=70:pool.setdefault(txt,dict(text=txt,key=key(txt),source=str(sf),evidence=s['evidence'],construction=o['construction']))
    nf=DATA/'idiom-guides'/f'{t}.json'
    if nf.exists():
        for o in native_wording(t,read(nf)):pool.setdefault(o['text'],o)
    for f in (DATA/'parent-edits'/t).glob('*.json'):
        from parent_search import expand
        s=read(f)
        try:opts=expand(s)
        except (AssertionError,TypeError,ValueError,KeyError):continue
        for o in opts:pool.setdefault(o['text'],dict(**o,source=str(f),evidence=s['evidence']))
    return pool

def observed_motion(folder,t):
    s=read(folder/'screen-scores.json');motion=s.get('executed_xy_yaw_speed_at_1_2_3_4s')
    if not motion and (folder/'live-motion.json').exists():motion=read(folder/'live-motion.json')
    if not motion:return {}
    e=fixed(WORK3/'evidence'/t/'ready.json');ticks=np.array([10,20,30,40]);original={}
    for k,b in e['trajectories'].items():
        a=np.asarray(b['simulated_poses']);v=np.linalg.norm(a[ticks,:2]-a[ticks-2,:2],axis=1)*5
        original[k]=np.column_stack((a[ticks],v))
    data={}
    for o in fixed(folder/'batch.json')['options']:
        arr=[]
        for k,track in motion[o['key']].items():
            a=np.asarray(track);b=original[k];v=np.column_stack((np.cos(b[:,2]),np.sin(b[:,2])));left=np.column_stack((-v[:,1],v[:,0]))
            diff=a[:,:2]-b[:,:2];ang=(a[:,2]-b[:,2]+np.pi)%(2*np.pi)-np.pi
            arr.append(np.column_stack(((diff*v).sum(1),(diff*left).sum(1),a[:,3]-b[:,3],ang)))
        data[o['text']]=np.mean(arr,axis=0)
    return data

def prediction(train,offers,z,model,vec):
    texts=list(train);m=len(texts);ys=np.array([train[t] for t in texts]).reshape(m,16)
    X=vec.transform([words(t,z['nav'],z['initial_mps']) for t in texts+offers]);P=model.predict(X)
    center=ys.mean(axis=0);scale=np.maximum(ys.std(axis=0),FLOOR);yn=(ys-center)/scale
    P=P-P[:m].mean(0)
    co=((P[:m]*yn).sum(0)+3)/((P[:m]*P[:m]).sum(0)+3);pooled=P*np.clip(co,.05,2.5)
    norm=normalize(X);sim=(norm@norm[:m].T).toarray()
    sizes=np.array([len(t.split()) for t in texts+offers]);K=.8*sim+.2*np.exp(-np.abs(sizes[:,None]-sizes[:m])/6)
    inv=np.linalg.inv(K[:m]+.45*np.eye(m));w=inv.sum(1);den=w.sum();proj=inv-np.outer(w,w)/den
    resid=yn-pooled[:m];alpha=proj@resid
    loo=resid-alpha/np.diag(proj)[:,None]
    skill=np.array([np.corrcoef(loo[:,i],resid[:,i])[0,1] if np.std(loo[:,i])*np.std(resid[:,i])>1e-8 else 0. for i in range(16)])
    local=(K[m:]@alpha+w@resid/den)*np.clip(skill,0,.8)
    y=(pooled[m:]+local)*scale+center
    y=np.clip(y,np.minimum(ys.min(0)-.45*scale,-FLOOR),np.maximum(ys.max(0)+.45*scale,FLOOR))
    return y,scale,skill

def rank(t,root,model,vec,rho):
    folders=sorted((root/t).glob('*/batch.json'))
    z=fixed(DATA/'pooled-motion'/f'{t}.json');c=constraints(t,z,use_active_parent=bool(folders))
    if c is None:return False
    W,gap,err,why=c;train={v:np.array(r['y']) for v,r in z['rows'].items()};train[z['original']]=np.zeros((4,4))
    if len(train)<6:return False
    pool=bank(t);seen=set(train)
    if len(folders)>=3 or any(not p.with_name('promotion.json').exists() for p in folders):return False
    feedback_count=0
    for f in folders:
        seen.update(o['text'] for o in fixed(f)['options']);extra=observed_motion(f.parent,t);feedback_count+=len(extra);train.update(extra)
    first=DATA/'screen/pooled'/t
    if (first/'screen-scores.json').exists():
        seen.update(o['text'] for o in fixed(first/'batch.json')['options']);train.update(observed_motion(first,t))
    if len(folders)>0 and feedback_count==0:return False
    for f in current_requests(t):seen.add(immutable_request(f)['proposal']['text'])
    for group in ('corner-beam','refine','local-conflict'):
        for f in (DATA/'screen'/group/t).glob('*/batch.json'):seen.update(o['text'] for o in fixed(f)['options'])
    # Expand only meaningful driver wordings, limiting each source to observable facts and its approved action.
    for text,o in list(pool.items()):
        for v in sorted(variants(text))[:10]:
            if v not in pool and len(v.split())<=65:pool[v]={**o,'text':v,'key':key(v)}
    offers=[x for x in pool if x not in seen and not re.search(r'\b(\w+)[\s-]+\1\b',x,re.I)]
    if not offers:return False
    y,scale,local=prediction(train,offers,z,model,vec)
    reliability=(np.abs(W*scale)@np.maximum(rho,0))/np.maximum(np.abs(W*scale).sum(1),1e-8)
    if max(reliability)<.06:return False
    margin=(y@W.T+gap)/np.maximum(err,np.maximum(.015,np.linalg.norm(W*scale,axis=1)*.40))
    score=margin.min(1)+.12*np.mean(np.clip(margin,-2,2),axis=1)
    score-=.002*np.abs(np.array([len(txt.split()) for txt in offers])-len(z['original'].split()))
    order=np.argsort(-score);picks=[];lex=[];counts=Counter()
    for i in order:
        txt=offers[i];o=pool[txt];tokens=set(re.findall(r'[a-z]+',txt.lower()))
        if counts[o['source']]>=4 or any(len(tokens&a)/max(1,len(tokens|a))>.96 for a in lex):continue
        picks.append({**o,'rank_score':float(score[i])});counts[o['source']]+=1;lex.append(tokens)
        if len(picks)>=10:break
    if not picks:return False
    dst=root/t/f'{len(folders):02d}';write(dst/'batch.json',dict(token=t,options=picks,measured_constraints=why,already_measured=len(train),natural_text_pool=len(offers),
            previous_round_measured=feedback_count,local_residual_correlations=local.tolist(),heldout_log_reliability=reliability.tolist()))
    (dst/'native-tree').touch();write(DATA/'screen-incoming'/f'pooledmotion-{time.time_ns()}-{t}-{len(folders)}.json',str(dst));return True
def promote(p,done):
    e=p/'promotion.json'
    if e.exists():return
    b=fixed(p/'batch.json');t=b['token'];r=fixed(p/'screen-scores.json')['results'];ans=[]
    if t not in done:
        for o in [o for o in b['options'] if r[o['key']]['accepted']][:3]:
            f=DATA/'adaptive-motion-proposals'/t/f'{o["key"]}.json'
            write(f,dict(token=t,text=o['text'],method='constraint_response_search',evidence=o['evidence'],parent=str(p),
                       strategy='用同场景实测文本响应和冻结评分中原危险对象或车身角点的分离方向选择文本，随后逐种子正式重放。',author_source=o['source']))
            try:ans.append(submit(t,f))
            except ValueError as ex:
                if 'duplicate' not in str(ex) and 'target reached' not in str(ex):raise
    write(e,{'official_requests':ans,'hits':sum(v['accepted'] for v in r.values())})
def main():
    with (DATA/'pooled-motion-model.pkl').open('rb') as fp:model,vec,rho=pickle.load(fp)
    root=DATA/'screen/pooled-rounds';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,l=acceptance_state();done.update(read(DATA/'accepted-pairs.json'));r=read(DATA/'roster.json')
        for f in root.glob('*/*/screen-scores.json'):promote(f.parent,done)
        q=len(list((DATA/'screen-incoming').glob('pooledmotion-*.json')))
        if q<5:
            best={}
            for k,x in l['runs'].items():
                t=k.split('/')[0]
                if t in done or not x['safe'] or not (DATA/'pooled-motion'/f'{t}.json').exists():continue
                if not ((DATA/'ttc-gradients'/f'{t}.json').exists() or (DATA/'exact-boundaries'/f'{t}.json').exists()):continue
                best[t]=max(best.get(t,0),x['mean'])
            group=Counter(r[f.parent.parent.name]['group'] for f in root.glob('*/*/batch.json'))
            ranklist=[];measured=sum(group.values())
            for t in best:
                n=len(list((root/t).glob('*/batch.json')))
                mark=root/t/f'checked-{n}'
                if n>=3 or mark.exists():continue
                if any(not f.with_name('promotion.json').exists() for f in (root/t).glob('*/batch.json')):continue
                near=False
                if n:
                    for f in (root/t).glob('*/screen-scores.json'):
                        near=near or any(v['safe'] and (v['above70']>=2 or v['mean']>best[t]+.015) for v in fixed(f)['results'].values())
                priority=0 if n==0 else 2
                if near and measured%3==0:priority=-1
                ranklist.append((priority,n,group[r[t]['group']],-best[t],t))
            for _,n,_,_,t in sorted(ranklist)[:18]:
                success=rank(t,root,model,vec,rho)
                if not success and (n==0 or all(observed_motion(f.parent,t) for f in (root/t).glob('*/batch.json'))):
                    (root/t).mkdir(exist_ok=True);(root/t/f'checked-{n}').touch()
                q+=int(success)
                if q>=8:break
        time.sleep(12)
if __name__=='__main__':
    with exclusive(DATA/'pooled-rounds.lock',wait=True):main()
