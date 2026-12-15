"""Construct a recording-permuted teacher residual with action, ego, and six known scores held fixed."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from calibrate import TASK,PILOT,OLD,read,sha,write
from scale_fit import ROOT,PACK,DENSE

SOURCE=TASK/'runtime/edge-full-controls/source-v1'; RAW=TASK/'runtime/corpus-raw/TRAIN'

def nuisance(poses,aux,logits):
    x,y,h=np.moveaxis(poses,-1,0)
    motion=np.stack([x/5,y/2,1.5*np.sin(h),1.5*(np.cos(h)-1)],-1).reshape(len(poses),64,32)
    state=np.broadcast_to((aux/np.array([12,3,.5,8,2,.4,5,1,.2,1,1,1,1,1,1,1,10,2,3,3,1,1,1,1],np.float32))[:,None,:],(len(poses),64,24))
    probs=np.exp(-np.logaddexp(0.,-logits.astype(np.float32)))
    return np.concatenate([np.ones((*poses.shape[:2],1),np.float32),motion,state,probs],-1)

def donors(recording):
    groups,count=np.unique(recording,return_counts=True)
    if max(count)>len(recording)//2:raise ValueError('No one-to-one disjoint recording derangement of this roster')
    rng=np.random.default_rng(271036);order=np.concatenate([rng.permutation(np.flatnonzero(recording==g)) for g in groups]);idx=np.empty(len(order),np.int64);idx[order]=np.roll(order,-int(max(count)))
    if np.any(recording[idx]==recording) or len(np.unique(idx))!=len(idx):raise ValueError('Recording residuals did not change recordings')
    return idx

def coefficients(gram,rhs):
    ridge=np.maximum(np.diag(gram),1.)*.01;ridge[0]=1e-7
    return np.linalg.solve(gram+np.diag(ridge),rhs).astype(np.float32)

def load_dense():
    folder=ROOT/'context';d=read(folder/'complete.json')
    if d['contract']!=sha(DENSE) or d['packed']!=sha(PACK/'complete.json'):raise ValueError('Changed conditional feature package')
    out={}
    for name in ('feature','predictable','logits','mean','std','donor'):
        f=folder/(name+'.npy')
        if sha(f)!=d['files'][f.name]:raise ValueError('Corrupt dense-score tensor')
        out[name]=np.load(f,mmap_mode='r')
    return out

def smoke_inputs(method):
    p=ROOT/'engineering-dsw';proof=read(p/'complete.json');full=PILOT/'fit/sft-g2/winner-271011';base=OLD/'pilot-grid/sft-g2/winner-271011/weights.pt';
    if proof['input_weights_sha256']!=sha(base) or not proof['all_raw_logits_and_ranks_exact']:raise ValueError('Different original student or true external teacher')
    with np.load(p/'actions.npz') as z,np.load(p/'teacher-values.npz') as sf,np.load(full/'actions.npz') as fullp,np.load(full/'training-labels.npz') as sup:
        t=z['tokens'].astype(str);order={k:i for i,k in enumerate(fullp['tokens'].astype(str))};ix=np.array([order[k] for k in t]);
        if not np.array_equal(sf['tokens'].astype(str),t) or not np.array_equal(fullp['poses'][ix],z['poses']):raise ValueError('Real DSW teacher and student command mismatch')
        poses=z['poses'];y=.5*(sup['native-student'][ix]+sf['values']);x=np.load(full/'latent.npy',mmap_mode='r')[ix]
    allts=np.load(RAW/'token.npy').astype(str);row={k:i for i,k in enumerate(allts)};ixraw=np.array([row[k] for k in t]);aux=np.load(RAW/'aux.npy',mmap_mode='r')[ixraw];rec=np.load(RAW/'session.npy')[ixraw].astype(str)
    h=np.load(p/'teacher-latent.npy');log=np.load(p/'teacher-logits.npy');g=nuisance(poses,aux,log);a=g.reshape(-1,g.shape[-1]).astype(np.float64);z=h.reshape(-1,256).astype(np.float64);coef=coefficients(a.T@a,a.T@z)
    return x,y,{'base':base,'feature':h,'predictable':g@coef,'logits':log,'mean':z.mean(0).astype(np.float32),'std':np.maximum(z.std(0),.05).astype(np.float32),'donor':donors(rec)}

def pack():
    signed=read(PACK/'complete.json');ts=np.load(PACK/'tokens.npy').astype(str);parentts=np.load(SOURCE/'token.npy')[np.load(SOURCE/'fit-rows.npy')].astype(str)
    if not np.array_equal(parentts,ts) or len(ts)!=72075 or signed['files']['tokens.npy']!=sha(PACK/'tokens.npy'):raise ValueError('Invalid dense source corpus')
    lookup=dict(zip(ts,range(len(ts)),strict=True));aux=np.load(SOURCE/'fit-aux.npy',mmap_mode='r');raw_tokens=np.load(RAW/'token.npy').astype(str);raw_logs=np.load(RAW/'session.npy').astype(str);record=dict(zip(raw_tokens,raw_logs,strict=True));lognames=np.array([record[k] for k in ts]);donor=donors(lognames)
    with TemporaryDirectory(dir=ROOT,prefix='.context-') as tmp:
        dest=Path(tmp)/'context';dest.mkdir();n=len(ts);h=np.lib.format.open_memmap(dest/'feature.npy','w+',np.float32,(n,64,256));pred=np.lib.format.open_memmap(dest/'predictable.npy','w+',np.float32,h.shape);log=np.lib.format.open_memmap(dest/'logits.npy','w+',np.float32,(n,64,6));
        gram=np.zeros((63,63),np.float64);rhs=np.zeros((63,256),np.float64);total=np.zeros(256,np.float64);square=np.zeros(256,np.float64);parts=[];seen=np.zeros(n,bool)
        for i in range(16):
            p=ROOT/f'part-{i:02}';proof=read(p/'teacher-complete.json');lf=p/'teacher-latent.npy';of=p/'teacher-logits.npy'
            if sha(lf)!=proof['latent_sha256'] or sha(of)!=proof['logits_sha256']:raise ValueError('Changed upstream action-conditioned tape')
            with np.load(p/'actions.npz') as z:ix=np.array([lookup[k] for k in z['tokens'].astype(str)]);poses=z['poses']
            hs=np.load(lf,mmap_mode='r');ls=np.load(of,mmap_mode='r');
            if hs.dtype!=np.float32 or hs.shape!=(len(ix),64,256) or ls.shape!=(len(ix),64,6) or seen[ix].any():raise ValueError('Invalid full action-conditioned stream')
            h[ix]=hs;log[ix]=ls;seen[ix]=True;parts.append((p,ix));sample=np.flatnonzero(ix%32==0)
            a=nuisance(poses[sample],aux[ix[sample]],ls[sample]).reshape(-1,63).astype(np.float64);z=np.asarray(hs[sample],np.float64).reshape(-1,256);gram+=a.T@a;rhs+=a.T@z
            for chunk in np.array_split(hs,16):
                arr=np.asarray(chunk,dtype=np.float64).reshape(-1,256);total+=arr.sum(0);square+=np.square(arr).sum(0)
        if not seen.all():raise ValueError('Dense source incomplete')
        coef=coefficients(gram,rhs);mu=total/(64*n);var=np.maximum(square/(64*n)-mu**2,0);res=np.zeros(256,np.float64)
        for p,ix in parts:
            with np.load(p/'actions.npz') as z:poses=z['poses']
            for ids in np.array_split(np.arange(len(ix)),16):
                current=ix[ids];y=nuisance(poses[ids],aux[current],log[current])@coef;pred[current]=y;err=(h[current]-y).astype(np.float64);res+=np.square(err).sum((0,1))
        for f in (h,pred,log):f.flush()
        del f,h,pred,log
        for key,val in [('mean',mu.astype(np.float32)),('std',np.maximum(np.sqrt(var),.05).astype(np.float32)),('donor',donor),('coefficients',coef)]:np.save(dest/(key+'.npy'),val)
        files={p.name:sha(p) for p in dest.glob('*.npy')};write(dest/'complete.json',{'contract':sha(DENSE),'packed':sha(PACK/'complete.json'),'files':files,'rows':n,'recordings':len(set(lognames)),
            'donors_different_recordings':bool(np.all(lognames!=lognames[donor])),'residual_variance_fraction':float(res.sum()/(64*n*var.sum()))});dest.rename(ROOT/'context')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['pack']);p.parse_args();pack()
