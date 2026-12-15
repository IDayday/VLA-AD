"""Predict within-scene changes from observed wording/trajectory pairs and validate rankings by leave-one-out."""
import re,time,json
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from state import DATA,WORK3,SEEDS,case,read,write,submit,exclusive
from screen_search import acceptance_state,key,fixed
from guided_candidates import proposals
from sequence_search import sentences
from control_tree import render
from summary import allowed_review_option

def terms(text):
    words=re.findall(r"[a-z]+",text.lower())
    short=' '.join(words)
    feat=Counter(words)
    for a,b in zip(words,words[1:]):feat[a+'_'+b]+=.75
    for i in range(len(short)-2):feat['#'+short[i:i+3]]+=.09
    feature_groups=('stop|standstill|stationary','wait|yield|hold','right|rightward','left|leftward',
                    'earl|before|approach|begin','once|after|until|clear','brak|slow|ease|deceler',
                    'follow|match|pace','steer|arc|turn|align','straight|unwind|center')
    for i,words_group in enumerate(feature_groups):
        if re.search(r'\b('+words_group+r')',short):feat['@'+str(i)]+=1.4
    return feat,len(words)
def encode(matrix):
    feats=[terms(x) for x in matrix];vocabulary={f:i for i,f in enumerate(sorted(set().union(*(set(v) for v,n in feats))))}
    x=np.zeros((len(feats),len(vocabulary)));size=[]
    for i,(v,n) in enumerate(feats):
        for k,w in v.items():x[i,vocabulary[k]]=w
        size.append(n)
    x/=np.maximum(np.linalg.norm(x,axis=1)[:,None],1e-8);n=np.asarray(size)
    return .78*x@x.T+.22*np.exp(-np.abs(n[:,None]-n[None,:])/7.)
def rankcorr(a,b):
    if min(np.std(a),np.std(b))<1e-7:return 0.
    return float(np.corrcoef(a,b)[0,1])
def score_against(plans,target,weights):
    scores=[];wt=[]
    for k in target:
        x=np.asarray(plans[k]['submitted_trajectory'])[1::2]
        y=target[k]['at_seconds_1_2_3_4']
        xy=np.asarray(y['xy_m']);yaw=np.deg2rad(np.asarray(y['heading_deg']))
        diff=np.linalg.norm(x[:,:2]-xy,axis=1)+1.5*np.abs((yaw-x[:,2]+np.pi)%(2*np.pi)-np.pi)
        scores.append(float(np.mean(diff)));wt.append(weights[k])
    return -float(np.average(scores,weights=wt))
def batch(t,dest):
    control=fixed(DATA/'control-language-targets'/f'{t}.json')
    parent=Path(control['parent']);base=fixed(parent/'decision.json');target=control['desired']
    weights={s:1. if base['scores'][s]['score']<.7 else .25 for s in target}
    e=fixed(WORK3/'evidence'/t/'ready.json');original=e['reasoning']
    cr=DATA/'cards'/f'{t}.json';sq=DATA/'sequences'/f'{t}.json';cc=DATA/'control-language'/f'{t}.json'
    candidates={}
    card=read(cr) if cr.exists() else {}
    seq=read(sq) if sq.exists() else {}
    for source,spec,opts in ((cr,card,proposals(card,e,original) if card.get('actions') and card.get('fact') else []),
                            (sq,seq,sentences(seq) if seq else []),
                            (cc,{},render(t,read(cc)) if cc.exists() else [])):
        if not opts:continue
        evidence=spec.get('evidence') or read(cc).get('evidence')
        if not evidence:continue
        for o in opts:
            txt=o['text']
            if txt==original or len(txt.split())>max(45,len(original.split())*2):continue
            candidates[txt]=dict(text=txt,key=key(txt),source=str(source),evidence=evidence,construction=o['construction'],
                                 source_hash=key(json.dumps(spec or read(source),sort_keys=True,ensure_ascii=False)))
    prior={};covered=set()
    for kind in ('search','sequence','refine'):
        for f in (DATA/'screen'/kind/t).glob('*/batch.json'):
            covered.update(o['text'] for o in fixed(f)['options'])
    roster=fixed(DATA/'roster.json')[t];review=fixed(Path(roster['prior_review']))
    for stage in (WORK3,DATA):
        for f in (stage/'jobs'/t).glob('*/decision.json'):
            d=read(f);shape=d['style'];txt=shape['corrected'];covered.add(txt)
            if stage==WORK3 and not allowed_review_option({'format':'v3','path':str(f.parent),'style':shape},review):continue
            if not d['safe']:continue
            p=f.with_name('inference.json');traj=read(p)['runs']
            prior[txt]=(score_against(traj,target,weights),d['mean'])
    pool=[o for x,o in candidates.items() if x not in covered]
    if len(prior)<6 or len(pool)<2:return 'too_few_distinct_texts'
    train=list(prior);n=len(train);kernel=encode(train+[o['text'] for o in pool])
    Y=np.array([prior[x] for x in train]);Y-=Y.mean(axis=0);Y/=np.maximum(Y.std(axis=0),1e-6)
    K=kernel[:n,:n];inv=np.linalg.inv(K+.2*np.eye(n))
    weights=inv.sum(axis=1);denom=weights.sum()
    projection=inv-np.outer(weights,weights)/denom
    alpha=projection@Y;intercept=weights@Y/denom
    # Leave each candidate out of both the regularized fit and the intercept.
    pred=Y-alpha/np.diag(projection)[:,None]
    coef=np.array([rankcorr(pred[:,i],Y[:,i]) for i in range(2)])
    if max(coef)<.08:return 'no_within_scene_predictive_signal'
    q=kernel[n:,:n];values=(q@alpha+intercept)@np.maximum(coef,0.)
    rank=np.argsort(-values);picked=[];groups=Counter()
    for j in rank:
        o=pool[int(j)];family=(o['source'],o['construction'])
        if groups[family]>=2:continue
        if any(kernel[n+j,n+k]>.94 for k in picked):continue
        picked.append(int(j));groups[family]+=1
        if len(picked)==8:break
    if not picked:return 'no_new_family'
    write(dest/'batch.json',{'token':t,'parent':str(parent),'options':[pool[i] for i in picked],
           'training_texts':n,'within_scene_correlations':coef.tolist(),'predicted_ranks':[float(values[i]) for i in picked]})
    (dest/'native-tree').touch()
    write(DATA/'screen-incoming'/f'rankresponse-{time.time_ns()}-{t}.json',str(dest))
    return 'requested'
def promote(p,done):
    end=p/'promotion.json'
    if end.exists():return
    b=read(p/'batch.json');r=read(p/'screen-scores.json')['results'];t=b['token'];sent=[]
    if t not in done:
        for o in [o for o in b['options'] if r[o['key']]['accepted']][:3]:
            if o.get('source_hash')!=key(json.dumps(read(Path(o['source'])),sort_keys=True,ensure_ascii=False)):continue
            f=DATA/'rank-proposals'/t/f'{o["key"]}.json'
            write(f,dict(token=t,text=o['text'],method='measured_response_search',parent=b['parent'],evidence=o['evidence'],
                strategy='以本场真实已测文本和三粒轨迹拟合与已验证参考的距离；只测试人工图证可支持且留一验证显示响应的语言族。',
                construction=o['construction'],source=o['source'],screen_receipt=str(p)))
            try:sent.append(submit(t,f))
            except ValueError as ex:
                if 'duplicate' not in str(ex) and 'target reached' not in str(ex):raise
    write(end,{'official_requests':sent,'screened':len(r),'positive':sum(z['accepted'] for z in r.values())})
def main():
    root=DATA/'screen/measured-response';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,l=acceptance_state();done.update(read(DATA/'accepted-pairs.json'))
        for p in root.glob('*/screen-scores.json'):promote(p.parent,done)
        if len(list((DATA/'screen-incoming').glob('rankresponse-*.json')))>=5:time.sleep(14);continue
        best={}
        for key0,v in l['runs'].items():
            t=key0.split('/')[0]
            if v['safe'] and t not in done:best[t]=max(v['mean'],best.get(t,0))
        ranked=sorted((v,t) for t,v in best.items() if v>=.52 and (DATA/'control-language-targets'/f'{t}.json').exists() and not (root/t/'outcome.json').exists() and not (root/t/'batch.json').exists())
        if not ranked:time.sleep(25);continue
        for _,t in ranked[-6:][::-1]:
            dest=root/t
            result=batch(t,dest);write(dest/'outcome.json',{'token':t,'status':result})
if __name__=='__main__':
    with exclusive(DATA/'response-rank.lock',wait=True):main()
