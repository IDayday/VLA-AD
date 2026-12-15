"""Replay each raw request from its own observable history and compare with a separate persistent policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import numpy as np
from credit_inertia import Tracker,observation,shift
from credit_inertia_formal_data import frame_window
from four_frame_emissions import BASE,MODES,rows
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from tracking_geometry import load_vocabulary

BETAS=(0.,.001,.0025,.005,.01,.02,.04,.08)


def initialize():
    global SIM
    SIM=Tracker()


def decision_matrix(q,ec,beta):
    return (q.astype(np.float64)[None,:]+np.where(ec,0.,beta*np.log(.01))).argmax(1).astype(np.int16)


def process(i):
    row=DATA[i];_,raw=frame_window(row);ticks=[observation(f,row['session']) for f in raw]
    np.testing.assert_array_equal(SOURCE['history'][i],[f['token'] for f in raw])
    valid=SOURCE['valid'][i];menu=SOURCE['ids'][i];q=SOURCE['score'][i]
    n=len(BETAS);picked=np.empty((2,4,n),np.int16);endpoint_size=np.empty_like(picked);begin=np.empty(4,np.int8)
    tracks={};edges={}
    for h in range(4):
        if not valid[h]:continue
        ids,inv=np.unique(menu[:,h].reshape(-1),return_inverse=True)
        if (ids<0).any():raise ValueError('Missing action at an available tick')
        state=SIM.run(ticks[h],SIM.vocabulary[ids])
        tracks[h]=state[inv].reshape(2,64,41,11)
        if h and h-1 in tracks:
            skip=shift(ticks[h-1],ticks[h])
            if skip:edges[h]=[SIM.comfort_matrix(tracks[h-1][k],tracks[h][k],skip) for k in range(2)]
    left=3
    while left>0 and left in edges:left-=1
    for depth in range(4):
        start=max(3-depth,left);begin[depth]=start
        for k in range(2):
            for b,beta in enumerate(BETAS):
                mapped=np.arange(64);initial=q[k,start].argmax()
                for h in range(start+1,4):
                    mapped=decision_matrix(q[k,h],edges[h][k],beta)[mapped]
                picked[k,depth,b]=menu[k,3,mapped[initial]]
                endpoint_size[k,depth,b]=len(set(mapped.tolist()))
    if not np.all(picked[:,:,0]==SOURCE['action'][i,:,3,None]):raise ValueError('Zero history weight changed a base command')
    # This receipt retains physical EC between the last two menus for independent chronological replay.
    return i,picked,endpoint_size,begin,(np.packbits(np.stack(edges[3]).reshape(2,-1),axis=1) if 3 in edges else np.zeros((2,512),np.uint8))


def main(a):
    global SOURCE,DATA
    root=BASE/('fixture' if a.fixture else a.scope)
    p=root/'emissions.npz';s=read(root/'PASS.json')
    if s['digest']!=sha(p) or s['published_outcome_access']:raise ValueError('Unverified observations')
    with np.load(p) as z:SOURCE={k:z[k] for k in z.files}
    full=rows(a.scope);DATA=[full[i] for i in SOURCE['index']]
    tokens=SOURCE['token'];N=len(DATA)
    out=root/'predictions';out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(N,a.workers),mp_context=mp.get_context('fork'),initializer=initialize) as pool:
        results=list(pool.map(process,range(N),chunksize=6))
    idx,chosen,counts,start,bits=[np.stack(v) for v in zip(*results,strict=True)]
    if not np.array_equal(idx,np.arange(N)):raise ValueError('Incomplete request forecasts')
    # When consecutive submitted requests share a raw snapshot, compare the complete local emission, including order and score.
    lookup={t:j for j,t in enumerate(tokens)};overlap=0
    memory=np.zeros((N,len(BETAS)),np.int16);memory.fill(-1)
    chronological=sorted(range(N),key=lambda j:(DATA[j].get('chain',DATA[j]['log_name']),int(SOURCE['clock'][j,3])))
    certificate_checked=np.zeros((N,len(BETAS)),bool);depths=np.zeros(N,int)
    for i in chronological:
        previous=lookup.get(SOURCE['history'][i,2])
        ids=SOURCE['ids'][i,1,3];score=SOURCE['score'][i,1,3]
        if previous is not None and (DATA[i].get('chain',DATA[i]['log_name'])!=DATA[previous].get('chain',DATA[previous]['log_name']) or
              'allowed_memory_predecessor' in DATA[i] and DATA[i]['allowed_memory_predecessor']!=tokens[previous]):previous=None
        if previous is None or start[i,1]==3:
            memory[i]=ids[score.argmax()];continue
        np.testing.assert_array_equal(SOURCE['ids'][previous,1,3],SOURCE['ids'][i,1,2])
        np.testing.assert_array_equal(SOURCE['score'][previous,1,3],SOURCE['score'][i,1,2])
        if (memory[previous]<0).any():raise ValueError('Online comparator attempted a future action')
        overlap+=1;depths[i]=depths[previous]+1
        table=np.unpackbits(bits[i,1]).reshape(64,64);old=SOURCE['ids'][i,1,2]
        for b,beta in enumerate(BETAS):
            op=np.flatnonzero(old==memory[previous,b])
            if len(op)!=1:raise ValueError('Actual earlier policy command missing')
            memory[i,b]=ids[decision_matrix(score,table,beta)[op[0]]]
            if depths[i]>=3 and start[i,3]==0 and counts[i,1,3,b]==1:
                if memory[i,b]!=chosen[i,1,3,b]:raise ValueError('Unique three-transition action disagrees with the online policy')
                certificate_checked[i,b]=True
    voc=load_vocabulary();policies=[]
    def export(name,action):
        path=out/(name+'.npz');tmp=path.with_suffix('.pending.npz')
        np.savez_compressed(tmp,token=tokens,action_id=action,poses=voc[action].astype(np.float32));tmp.replace(path)
        policies.append({'name':name,'path':str(path),'interval':.1,'sha256':sha(path)})
    for k,kind in enumerate(MODES):
        for depth in range(4):
            for b,beta in enumerate(BETAS):
                if depth==0 and beta!=0:continue
                export(f'four-{kind}-d{depth}-b{round(10000*beta):04d}',chosen[:,k,depth,b])
    for b,beta in enumerate(BETAS):export(f'four-snapshot-online-b{round(10000*beta):04d}',memory[:,b])
    pd=out/'diagnostics.npz';np.savez_compressed(pd,token=tokens,chosen=chosen,cardinality=counts,first=start,online=memory,
                 checked=certificate_checked,depth=depths,history=SOURCE['history'])
    atomic_json(out/'policies.json',{'policies':policies})
    atomic_json(out/'PASS.json',{'status':'PASS','scope':a.scope,'rows':N,'policies':len(policies),'input':sha(p),
        'identical_cross_request_snapshot_emissions':overlap,'three_edge_online_checks':certificate_checked.sum(0).tolist(),
        'betas':list(BETAS),'diagnostics':sha(pd),'valid_four_snapshots':int((start[:,3]==0).sum()),
        'online_label':'Snapshot emissions, separately maintained across consecutive submitted requests in the same log/branch.'})
    print(N,overlap,certificate_checked.sum(0).tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True,choices=('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'))
    p.add_argument('--fixture',action='store_true');p.add_argument('--workers',type=int,default=30);main(p.parse_args())
