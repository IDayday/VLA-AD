"""Select routed held-out examples using all 33 candidates, then select a shared stream."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict, Counter
import sys,json
import numpy as np
TASK=Path(__file__).resolve().parents[1]
W=TASK.parent
OLD=W/'1113-operator_repair_case_figure'
sys.path.insert(0,str(OLD/'code'))
from common import inputs,read
LABELS=['Farther forward','Shorter advance','Farther left','Farther right']
TOL=1e-8

def load_router_ranks():
    ranks = {}
    for scene in read(TASK / 'all_candidate_evidence.json'):
        scores = np.asarray(scene['u'])
        assert scene['ids'] == list(range(33)) and np.isfinite(scores).all()
        # Compare against every candidate, including identity. Exact ties share a rank.
        ranks[scene['token']] = 1 + (scores[:, None] > scores[None, :]).sum(axis=0)
        assert ranks[scene['token']][scene['selected']] == 1
    return ranks

def effects(end):
    dx,dy=(end-end[0]).T
    labels=np.argmax([dx/2,-dx/2,dy,-dy],axis=0)
    return labels

def select():
    contract,fb,meta,policy,receipt,ev=inputs()
    ids=ev['indices']; choice=ev['choice']; u=ev['scores']; row=np.arange(len(ids))
    assert np.array_equal(ids,meta['indices']['TEST']) and np.array_equal(u.argmax(1),choice)
    arrays={k:np.load(v,mmap_mode='r') for k,v in fb['arrays'].items() if k in ['trajectories','conditional_own','conditional_marginal','terms','edge']}
    p=arrays['trajectories']; own=arrays['conditional_own'][ids]; margin=arrays['conditional_marginal'][ids]
    h=own.mean(2); mg=margin.mean(2)
    scene=read(contract['neutral_scene_table']['path'])['rows']
    train=np.array(meta['indices']['TRAIN']); mean=np.zeros((33,2))
    for chunk in np.array_split(train,90):
        end=p[chunk,:,:,-1,:2].astype(float)
        mean+=(end-end[:,:1]).sum((0,2))
    mean/=len(train)*5
    prev=np.load(fb['previous'])[ids]; loc={i:j for j,i in enumerate(ids)}
    term=arrays['terms'][ids]; ed=arrays['edge'][ids]
    deployed=term[:,:,:,2].copy(); selected_next_change=np.zeros_like(deployed)
    for j,v in enumerate(prev):
        if v not in loc:continue
        t=loc[v]; edge=ed[j,:,:,choice[t]].T
        deployed[j]=term[j,:,:,0]+edge*(term[j,:,:,1]-term[j,:,:,0])
        next_edge=ed[j,:,choice[j],:].T.astype(np.float64)
        selected_next_change[t]=(next_edge-next_edge[:1])*(term[j,choice[j],:,1]-term[j,choice[j],:,0])
    assert np.allclose(deployed[row,choice],ev['selected_per_noise'],atol=1e-7,rtol=0)
    assert np.allclose(own[:,0],ev['Base_per_noise'],atol=1e-7,rtol=0)
    dg=deployed-deployed[:,:1]+selected_next_change
    realized=deployed.mean(2); gain=realized[row,choice]-realized[:,0]
    ok=np.ones(len(ids),bool); stream=np.ones((len(ids),5),bool)
    for ar in [own,margin,deployed,dg]:
        z=ar.mean(2);ok &= z.max(1)-z[row,choice]<TOL
        stream &= ar.max(1)-ar[row,choice]<TOL
    six=read(OLD/'v1_2/SELECTION.json')['specs']
    six_tokens={s['token'] for s in six}
    pool=defaultdict(list)
    for j in np.flatnonzero(ok & ((gain>=10)|(choice==0))):
        i=int(ids[j]);k=int(choice[j]);sc=scene[i]
        if sc['token'] in six_tokens or not Path(sc['front_image_path']).is_file():continue
        bestscene=None
        for n in np.flatnonzero(stream[j]):
            scores=deployed[j,:,n];a=p[i,:,n,:,:2].astype(float);end=a[:,-1];labels=effects(end)
            if k and min(scores[k]-scores[0],own[j,k,n]-own[j,0,n])<10:continue
            candidates=np.flatnonzero((scores<scores[k]-1)&(realized[j]<realized[j,k]-.1)&(np.arange(33)!=0))
            if len(candidates)<2:continue
            delta=end-end[0]; units=delta/[2.,1.]; pop=mean[k]/[2.,1.]
            cos=float(units[k]@pop/max(np.linalg.norm(units[k])*np.linalg.norm(pop),1e-10))
            sep=np.linalg.norm(a[:,None]-a[None,:],axis=-1).max(2)
            for x,y in combinations(candidates,2):
                if labels[x]==labels[y]:continue
                slots=[k,0,x,y] if k else [0,x,y]
                mindist=min(sep[s,t] for s,t in combinations(slots,2))
                if mindist<.35:continue
                # Reward visibly different motion, lower-scoring foils, and agreement with TRAIN mean direction.
                merit=(min(mindist,4)*4+min(scores[k]-max(scores[x],scores[y]),60)*.22
                       +cos*12+min(gain[j],85)*.3+(scores[k]-scores[0])*.08
                       +3*(k!=0 and labels[k] not in (labels[x],labels[y])))
                if bestscene and bestscene['merit']>=merit:continue
                def fl(vec):return [float(vec[s]) for s in slots]
                bestscene=dict(index=i,test_row=int(j),token=sc['token'],session=sc['session'],front=sc['front_image_path'],operator=k,noise=int(n),slots=list(map(int,slots)),u=fl(u[j]),score=fl(scores),mean_score=fl(realized[j]),mean_gain=float(gain[j]),tags=['Original' if s==0 else LABELS[labels[s]] for s in slots],dxy=[delta[s].tolist() for s in slots],context=('junction' if sc['current_intersection'] else 'road segment'),speed=sc['initial_speed'],ties=int(np.sum(abs(realized[j]-realized[j,k])<TOL)),stream_ties=int(np.sum(abs(scores-scores[k])<TOL)),min_sep=float(mindist),cos=cos,merit=float(merit))
        if bestscene:pool[k].append(bestscene)
    bank=[max(pool[k],key=lambda a:a['merit']) for k in range(1,33) if pool[k]]
    identity=sorted(pool[0],key=lambda a:-a['merit'])[:2]
    used={a['token'] for a in bank};groups=[]
    for k in range(1,33):
        for tag in LABELS:
            cand=[a for a in pool[k] if a['tags'][0]==tag and a['token'] not in used and a['mean_gain']>=20]
            cand.sort(key=lambda a:-a['merit'])
            seen=set();trio=[]
            for a in cand:
                if a['session'] not in seen:trio.append(a);seen.add(a['session'])
                if len(trio)==3:break
            if len(trio)==3:groups.append((min(x['merit'] for x in trio),k,tag,trio))
    groups.sort(key=lambda v:-v[0]);cross=[];counts=Counter()
    while len(cross)<6:
        avail=[z for z in groups if z[1] not in [a[0]['operator'] for a in cross]]
        if not avail:break
        _,k,tag,trio=max(avail,key=lambda z:z[0]-counts[z[2]]*22)
        counts[tag]+=1;cross.append(trio)
    data=dict(bank=bank,cross=cross,identity=identity,six=six,coverage={k:len(pool[k]) for k in range(33)},train_mean=mean.tolist(),config=policy['config'],receipt=policy['receipt'],test_result=receipt['result'],feedback=contract['feedback'],population=len(ids))
    (TASK/'cases.json').write_text(json.dumps(data,indent=2))
    print('coverage',data['coverage'],'bank',len(bank),'cross',len(cross),'identity',len(identity))
    print('bank effects / margins:',[(a['operator'],round(a['mean_gain']),round(a['min_sep'],1),a['tags'],round(a['cos'],2)) for a in bank])
    print('cross',[(z[0]['operator'],z[0]['tags'][0]) for z in cross])
    assert len(bank)==32 and len(cross)>=6 and len(identity)>=2
if __name__=='__main__':select()

