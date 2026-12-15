"""Rank visually approved driving texts by the motion shifts they predict across prior, paired trials."""
import json,pickle,time,re
from pathlib import Path
from collections import Counter
import numpy as np
from state import DATA,WORK3,read,write,submit,exclusive
from screen_search import acceptance_state,key,fixed
from corner_search import bank
from pooled_motion import words,FLOOR

def objective(t,z):
    dirs=[];guide=DATA/'exact-boundaries'/f'{t}.json'
    if guide.exists():
        c=fixed(guide)
        if c['status']=='evaluated' and c['closest']:
            best=c['closest'][0]
            for v in best['by_seed'].values():
                if v.get('depth_m',0)<=0 or v['worst_s']<.45:continue
                f,l=v['required_forward_left_m'];size=np.hypot(f,l)
                if size<1e-7:continue
                f,l=f/size,l/size;lever=3.7 if v['corner'].startswith('front') else -1.
                side=1.03 if v['corner'].endswith('left') else -1.03
                weight=np.exp(-.5*((np.arange(1,5)-v['worst_s'])/.70)**2)
                vec=np.tile([f,l,0.,-side*f+lever*l],(4,1))*weight[:,None]
                dirs.append(vec)
            if dirs:return 'clearance_at_measured_body_corner',np.stack(dirs)
    path=DATA/'control-language-targets'/f'{t}.json'
    if path.exists():
        v=fixed(path)
        for k,raw in v['prior'].items():
            before=raw['at_seconds_1_2_3_4'];after=v['desired'][k]['at_seconds_1_2_3_4']
            y=np.deg2rad(before['heading_deg']);tang=np.column_stack((np.cos(y),np.sin(y)));normal=np.column_stack((-tang[:,1],tang[:,0]))
            diff=np.array(after['xy_m'])-before['xy_m']
            d=np.column_stack(((diff*tang).sum(1),(diff*normal).sum(1),np.array(after['speed_mps'])-before['speed_mps'],
                         (np.deg2rad(after['heading_deg'])-y+np.pi)%(2*np.pi)-np.pi))
            d=d/np.array([.35,.12,.3,.035])**2
            if np.linalg.norm(d)>.1:dirs.append(d/np.linalg.norm(d))
        if dirs:return 'validated_local_steering_or_pace',np.stack(dirs)
    return None,None
def alternatives(t):
    opts=bank(t)
    seq=DATA/'sequences'/f'{t}.json';event=DATA/'event-strategy'/f'{t}.json'
    if event.exists():
        z=read(event)
        for o in z['options']:
            a=o['first'].strip().rstrip('.');b=o['hold'].strip().rstrip('.');c=o['release'].strip().rstrip('.')
            forms=[a+'. '+b+'. '+c+'.',c+'. '+a+'. '+b+'.',a+'. '+c+'. '+b+'.']
            for txt in forms:opts.setdefault(txt,dict(text=txt,key=key(txt),evidence=z['evidence'],source=str(event),family_weight=1))
    return opts
def choose(t,model,vec,rho,root):
    store=DATA/'pooled-motion'/f'{t}.json';src=fixed(store);name,dirs=objective(t,src)
    if dirs is None:return False
    choices=alternatives(t);prior=src['rows'];known=set(prior)|{src['original']}
    for kind in ('search','sequence','refine','corner-beam','local-conflict','measured-response'):
        for p in (DATA/'screen'/kind/t).glob('*/batch.json'):known.update(o['text'] for o in fixed(p)['options'])
    offers=[x for k,x in choices.items() if k not in known]
    if len(offers)<2:return False
    train=list(prior)
    if len(train)<5:return False
    X=vec.transform([words(k,src['nav'],src['initial_mps']) for k in train]+[words(o['text'],src['nav'],src['initial_mps']) for o in offers]);P=model.predict(X)
    m=len(train);Y=np.array([prior[k]['y'] for k in train]).reshape(m,16)
    P=P-P[:m].mean(0);center=Y.mean(0);scale=np.maximum(Y.std(0),FLOOR)
    # Learn only a small per-scene rescaling from completed trials. Held-out driving-log accuracy gates deployment.
    Yn=(Y-center)/scale;diag=((P[:m]*Yn).sum(0)+3)/((P[:m]*P[:m]).sum(0)+3)
    corr=np.maximum(rho,0.);weights=np.stack([d.flatten() for d in dirs])
    reliability=np.mean(np.sum(np.abs(weights*scale)*corr,axis=1)/np.maximum(1e-9,np.sum(np.abs(weights*scale),axis=1)))
    if reliability<.035:return False
    calibrated=P[m:]*scale*np.clip(diag,.1,2.5)
    weights=weights/np.maximum(np.linalg.norm(weights*scale,axis=1,keepdims=True),1e-8)
    scores=(calibrated@weights.T).min(axis=1);ranks=np.argsort(-scores)
    picked=[];source_counts=Counter();seen_lex=[]
    for i in ranks:
        o=offers[i];w=set(re.findall(r"[a-z]+",o['text'].lower()))
        if source_counts[o['source']]>=3 or any(len(w&other)/max(1,len(w|other))>.94 for other in seen_lex):continue
        picked.append({**o,'predicted_relative_motion':float(scores[i])});seen_lex.append(w);source_counts[o['source']]+=1
        if len(picked)>=8:break
    if not picked:return False
    dst=root/t;write(dst/'batch.json',dict(token=t,options=picked,objective=name,local_fit_count=m,heldout_log_axis_reliability=float(reliability)))
    (dst/'native-tree').touch();write(DATA/'screen-incoming'/f'pooled-{time.time_ns()}-{t}.json',str(dst));return True
def promote(p,done):
    end=p/'promotion.json'
    if end.exists():return
    cfg=read(p/'batch.json');res=read(p/'screen-scores.json')['results'];t=cfg['token'];out=[]
    if t not in done:
        for o in [x for x in cfg['options'] if res[x['key']]['accepted']][:3]:
            path=DATA/'pooled-proposals'/t/f'{o["key"]}.json'
            write(path,dict(token=t,text=o['text'],method='pooled_response_search',parent=str(p),evidence=o['evidence'],
                  strategy='按其他日志校验过的文字—动作响应及本案已测轨迹，筛选能在原风险前沿需要方向改变行驶的图证决策。',
                  motion_objective=cfg['objective'],author_source=o['source']))
            try:out.append(submit(t,path))
            except ValueError as e:
                if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
    write(end,{'official_requests':out,'hits':sum(v['accepted'] for v in res.values()),'screened':len(res)})
def main():
    model_file=DATA/'pooled-motion-model.pkl'
    while not model_file.exists():
        if (DATA/'target-reached').exists():return
        time.sleep(12)
    with model_file.open('rb') as fp:model,vec,rho=pickle.load(fp)
    root=DATA/'screen/pooled';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,l=acceptance_state();done.update(read(DATA/'accepted-pairs.json'));r=read(DATA/'roster.json')
        for f in root.glob('*/screen-scores.json'):promote(f.parent,done)
        wait=len(list((DATA/'screen-incoming').glob('pooled-*.json')))
        if wait<4:
            best={}
            for k,v in l['runs'].items():
                t=k.split('/')[0]
                if v['safe'] and t not in done and (DATA/'pooled-motion'/f'{t}.json').exists() and not (root/t/'outcome.json').exists() and not (root/t/'batch.json').exists():best[t]=max(v['mean'],best.get(t,0))
            group=Counter(r[f.parent.name]['group'] for f in root.glob('*/batch.json'))
            for t in sorted(best,key=lambda x:(group[r[x]['group']],-best[x],x))[:12]:
                ok=choose(t,model,vec,rho,root);write(root/t/'outcome.json',{'submitted_for_screening':ok})
                wait+=int(ok)
                if wait>=6:break
        time.sleep(12)
if __name__=='__main__':
    with exclusive(DATA/'pooled-search.lock',wait=True):main()
