"""Learn proposal rankings from within-scene measured text interventions, with held-out driving-log diagnostics."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import hashlib,math,re,time,pickle
import numpy as np
from state import DATA,WORK3,read,write,case,atomic,SEEDS
from summary import allowed_review_option

def motion(track,base):
    a=np.array(track['simulated_poses']);b=np.array(base['simulated_poses'])
    ids=np.array([10,20,30,40]);heading=b[ids,2];v=np.column_stack((np.cos(heading),np.sin(heading)))
    normal=np.column_stack((-v[:,1],v[:,0]));xy=a[ids,:2]-b[ids,:2]
    va=np.linalg.norm(a[ids,:2]-a[ids-2,:2],axis=1)*5
    vb=np.linalg.norm(b[ids,:2]-b[ids-2,:2],axis=1)*5
    yaw=(a[ids,2]-heading+np.pi)%(2*np.pi)-np.pi
    return np.column_stack(((xy*v).sum(1),(xy*normal).sum(1),va-vb,yaw))

def collect(args):
    t,meta,exclude=args;dst=DATA/'pooled-motion'/f'{t}.json'
    if dst.exists():return
    e=read(WORK3/'evidence'/t/'ready.json');hist=e['trajectories'];review=read(Path(meta['prior_review']))
    rows={};original=e['reasoning'];v=math.hypot(*e['ego_velocity'][-1][:2])
    for root in [WORK3,DATA]:
        for f in (root/'jobs'/t).glob('*/decision.json'):
            d=read(f);shape=d['style'];txt=shape['corrected']
            if txt==original or txt in rows:continue
            if root==WORK3 and not allowed_review_option({'path':str(f.parent),'format':'v3','style':shape},review):continue
            if root==DATA and t+'/'+f.parent.name in exclude:continue
            run=read(f.with_name('scoring.json'))
            delta=np.stack([motion(run[str(s)],hist[str(s)]) for s in SEEDS])
            if not np.isfinite(delta).all():continue
            rows[txt]={'y':np.round(delta.mean(axis=0),5).tolist(),'by_seed_final_xy':np.round(delta[:,-1,:2],4).tolist(),'path':str(f.parent)}
    write(dst,{'token':t,'log':case(t)['query']['log_name'],'nav':e['input']['navigation'],'initial_mps':v,'original':original,'rows':rows})
def words(text,nav,pace):
    w=re.findall(r"[a-z]+",text.lower());sent=re.split(r'(?<=[.!?])\s+',text.strip())
    s=0 if pace<.6 else 1 if pace<3 else 2 if pace<7 else 3
    out=Counter()
    for n in (1,2,3):
        for i in range(len(w)-n+1):
            gram=' '.join(w[i:i+n])
            out['W:'+gram]=1.
            if n<=2:
                out[f'V{s}:'+gram]=.7
                out[f'N{nav}:'+gram]=.45
    for label,part in [('first',w[:5]),('last',re.findall(r'[a-z]+',sent[-1].lower())[:5])]:
        for n in (1,2,3):
            if len(part)>=n:out[label+'='+' '.join(part[:n])]=1.
    out['sentence_count']=len(sent)*.45;out['words_count']=len(w)*.035
    return dict(out)
def fold(log):return int.from_bytes(hashlib.sha256(log.encode()).digest()[:2],'little')%5
FLOOR=np.array([.08,.035,.07,.009]*4)
def matrix(data,vectorizer=None,fit=False):
    from sklearn.feature_extraction import DictVectorizer
    from scipy import sparse
    if fit:vectorizer=DictVectorizer(dtype=np.float32)
    feats=[];ys=[];logs=[];scenes=[];groups={};normalizers={}
    for t,z in data.items():
        if len(z['rows'])<5:continue
        start=len(feats);rows=list(z['rows'].items());y=np.asarray([v['y'] for _,v in rows]).reshape(-1,16)
        center=y.mean(0);scale=np.maximum(y.std(0),FLOOR)
        normalizers[t]=(center,scale);ys.extend((y-center)/scale)
        for txt,_ in rows:feats.append(words(txt,z['nav'],z['initial_mps']));logs.append(fold(z['log']));scenes.append(t)
        groups[t]=(start,len(feats))
    x=vectorizer.fit_transform(feats) if fit else vectorizer.transform(feats)
    # Remove each scene's feature mean. Every training comparison therefore uses identical scene observations.
    centered=[]
    for t,(lo,hi) in groups.items():
        block=x[lo:hi];u=sparse.csr_matrix(block.mean(axis=0));centered.append(block-sparse.vstack([u]*(hi-lo)))
    X=sparse.vstack(centered,format='csr');return X,np.array(ys,dtype=np.float32),np.array(logs),groups,normalizers,vectorizer
def main():
    from sklearn.linear_model import Ridge
    roster=read(DATA/'roster.json');L=read(DATA/'ledger-state.json')
    bad={k for k,v in L['audit'].items() if v['verdict']=='exclude' or v['execution_alignment'] in ('opposed','uncertain')}
    with ThreadPoolExecutor(4) as pool:list(pool.map(collect,[(t,r,bad) for t,r in roster.items()]))
    data={p.stem:read(p) for p in (DATA/'pooled-motion').glob('*.json')}
    X,Y,F,groups,norm,vectorizer=matrix(data,fit=True)
    out=np.zeros_like(Y)
    for j in range(5):
        model=Ridge(alpha=80.,solver='lsqr',fit_intercept=False,tol=1e-3,max_iter=100).fit(X[F!=j],Y[F!=j]);out[F==j]=model.predict(X[F==j])
    rho=[]
    for i in range(16):
        rho.append(float(np.corrcoef(Y[:,i],out[:,i])[0,1]) if np.std(Y[:,i])*np.std(out[:,i]) else 0.)
    model=Ridge(alpha=80.,solver='lsqr',fit_intercept=False,tol=1e-3,max_iter=100).fit(X,Y)
    with atomic(DATA/'pooled-motion-model.pkl') as tmp:
        with tmp.open('wb') as f:pickle.dump((model,vectorizer,np.array(rho)),f)
    write(DATA/'pooled-motion-calibration.json',dict(distinct_scenes=len(groups),sampled_versions=len(Y),features=X.shape[1],
        by_driving_log_fivefold_correlations=np.array(rho).reshape(4,4).tolist(),axes=['along_m','left_m','speed_mps','yaw_rad'],times_s=[1,2,3,4],
        rationale='Within-scene centering, predictions held out by driving log. Model ranks scene-authorized candidate texts only.'))
    print(len(groups),len(Y),np.round(np.array(rho).reshape(4,4),3),flush=True)
if __name__=='__main__':main()
