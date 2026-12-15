"""Independent four-slot decisions and exact subset checks for a local-emission planner under fixed physics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import multiprocessing as mp
import numpy as np
from credit_inertia import Tracker
from credit_inertia_agentinput import tracker_state
from credit_inertia_agentinput_export import requests
from four_frame_replay import BETAS,decision_matrix
from four_frame_emissions import MODES
from legal_four_emissions import BASE
from pack_labels import atomic_json
from residual_panel import read,sha
from tracking_geometry import load_vocabulary


def init():
    global TR
    TR=Tracker()


def physical(i):
    # This function never accesses raw source IDs, clocks, or older requests.
    local=D['local'][i];ids=D['ids'][i];valid=D['valid'][i];q=D['score'][i]
    sim={};tables={};checked=0;mismatches=0
    for h in range(4):
        if not valid[h]:continue
        ms,inv=np.unique(ids[:,h].reshape(-1),return_inverse=True)
        st=local[h].copy();st[:3]=0.
        canonical=TR.run(tracker_state(st),TR.vocabulary[ms]);sim[h]=canonical[inv].reshape(2,64,41,11)
        if h-1 not in sim:continue
        tables[h]=[TR.comfort_matrix(sim[h-1][n],sim[h][n],5) for n in range(2)]
        # Compare canonical physical features to two genuine local-pose official calculations per edge.
        rr=np.asarray([i%64,(i+17)%64]);cc=np.asarray([(i*3+1)%64,(i*13+2)%64])
        before=TR.run(tracker_state(local[h-1],prior=True),TR.vocabulary[ids[1,h-1,rr]])
        current=TR.run(tracker_state(local[h]),TR.vocabulary[ids[1,h,cc]])
        direct=TR.comfort_matrix(before,current,5).diagonal()
        mismatches+=int((direct!=tables[h][1][rr,cc]).sum());checked+=2
    left=3
    while left>0 and left in tables:left-=1
    picks=np.empty((2,4,len(BETAS)),np.int16);card=np.empty_like(picks);start=np.zeros(4,np.int8)
    for dep in range(4):
        s=max(left,3-dep);start[dep]=s
        for n in range(2):
            for b,beta in enumerate(BETAS):
                mapping=np.arange(64)
                for j in range(s+1,4):mapping=decision_matrix(q[n,j],tables[j][n],beta)[mapping]
                picks[n,dep,b]=ids[n,3,mapping[q[n,s].argmax()]]
                card[n,dep,b]=len(set(mapping.tolist()))
    if not np.all(picks[:,:,0]==D['action'][i,:,3,None]):raise ValueError('Zero penalty changed a physical command')
    packed=np.stack([np.packbits(tables[k][1].reshape(-1)) if k in tables else np.zeros(512,np.uint8) for k in (1,2,3)])
    return picks,card,start,packed,checked,mismatches


def run(a):
    global D
    root=BASE/('fixture' if a.fixture else a.scope);p=root/'emissions.npz';s=read(root/'PASS.json')
    if s['sha256']!=sha(p):raise ValueError('Current sensor input receipt mismatch')
    with np.load(p) as z:D={k:z[k] for k in z.files}
    n=len(D['index']);rows=requests(a.scope);rows=[rows[i] for i in D['index']]
    with ProcessPoolExecutor(max_workers=min(n,a.workers),initializer=init,mp_context=mp.get_context('fork')) as workers:
        rr=list(workers.map(physical,range(n),chunksize=6))
    picks,card,start,bits,checked,mismatches=[np.stack(x) for x in zip(*rr,strict=True)]
    # Only this separate online comparator can access ordering, branch boundaries and previous issued commands.
    ids=D['ids'][:,1];score=D['score'][:,1];tok=D['token'];by={t:i for i,t in enumerate(tok)}
    prev=np.full(n,-1,int)
    for j,r in enumerate(rows):
        t=D['history'][j,2];old=by.get(t)
        if old is None or start[j,1]==3:continue
        if r.get('chain',r['log_name'])!=rows[old].get('chain',rows[old]['log_name']):continue
        if 'allowed_memory_predecessor' in r and r['allowed_memory_predecessor']!=t:continue
        dt=D['schedule_clock'][j,-1]-D['schedule_clock'][j,-2]
        if not 0<dt<=550000 or round(dt/100000)!=5:continue
        prev[j]=old
    chrono=np.argsort(D['schedule_clock'][:,-1],kind='stable');online=np.full((n,len(BETAS)),-1,np.int16)
    cert=np.zeros((n,len(BETAS)),bool);depth=np.zeros(n,int);pair_eq=0;frame_eq=0
    for j in chrono:
        i=prev[j]
        if i<0:online[j]=ids[j,3,score[j,3].argmax()];continue
        if np.any(online[i]<0):raise ValueError('Noncausal online schedule')
        np.testing.assert_array_equal(ids[j,2],ids[i,3]);np.testing.assert_array_equal(score[j,2],score[i,3]);frame_eq+=1
        for d in (0,1):
            if start[j,3]<=d and start[i,3]<=d+1 and np.array_equal(D['history'][j,d:d+2],D['history'][i,d+1:d+3]):
                np.testing.assert_array_equal(bits[j,d],bits[i,d+1]);pair_eq+=1
        ec=np.unpackbits(bits[j,2]).reshape(64,64);depth[j]=1+depth[i]
        for b,beta in enumerate(BETAS):
            js=np.flatnonzero(ids[j,2]==online[i,b])
            if len(js)!=1:raise ValueError('Previous executed menu member changed')
            online[j,b]=ids[j,3,decision_matrix(score[j,3],ec,beta)[js[0]]]
            if depth[j]>=3 and start[j,3]==0 and card[j,1,3,b]==1:
                if online[j,b]!=picks[j,1,3,b]:raise ValueError('Certified singleton differs from true online action')
                cert[j,b]=True
    out=root/'predictions';out.mkdir(parents=True,exist_ok=True);voc=load_vocabulary();spec=[]
    def export(name,chosen):
        f=out/(name+'.npz');np.savez_compressed(f,token=tok,action_id=chosen,poses=voc[chosen]);spec.append({'name':name,'path':str(f),'interval':.1})
    for m,mode in enumerate(MODES):
        for d in range(4):
            for b,beta in enumerate(BETAS):
                if d or not beta:export(f'four-{mode}-d{d}-b{round(beta*10000):04d}',picks[:,m,d,b])
    for b,beta in enumerate(BETAS):export(f'four-snapshot-online-b{round(beta*10000):04d}',online[:,b])
    f=out/'diagnostics.npz'
    np.savez_compressed(f,token=tok,chosen=picks,cardinality=card,first=start,online=online,checked=cert,depth=depth)
    atomic_json(out/'policies.json',{'policies':spec})
    atomic_json(out/'PASS.json',{'status':'PASS','rows':n,'scope':a.scope,'policies':len(spec),'source':sha(p),'diagnostics':sha(f),
             'same_snapshot_emissions_across_requests':frame_eq,'same_complete_EC_matrices_across_requests':pair_eq,
             'canonical_vs_localpose_physics_spot_entries':int(checked.sum()),'physics_spot_disagreements':int(mismatches.sum()),
             'eligible_complete_online_window':int(((depth>=3)&(start[:,3]==0)).sum()),'three_step_certified_online_equal':cert.sum(0).tolist(),
             'betas':BETAS,'independent_input':'no raw timestamp, frame ID or world pose in current-frame policy'})
    print('actual',n,frame_eq,pair_eq,checked.sum(),mismatches.sum(),cert.sum(0).tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);p.add_argument('--fixture',action='store_true');p.add_argument('--workers',type=int,default=42);run(p.parse_args())
