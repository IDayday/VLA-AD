"""Hold the history weight and episode roots fixed while changing access to the previous VLA decision."""
import argparse
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from tracking_geometry import load_vocabulary

BETA=.01
OUT=ROOT/'runs/three-references-v1'
KEYS=('base','reconstructed-common','exact-base','actual-recurrent','reconstructed-all')
REG=ROOT/'notes/three-references.md'


def run(scope,fixture):
    obs=ROOT/'cache/agentinput-inertia-v1'/scope
    graph=ROOT/'cache/agentinput-memory-edges-v1'/('fixture' if fixture else scope)
    f=graph/'table.npz';proof=read(graph/'PASS.json')
    if proof['digest']!=sha(f):raise ValueError('Changed sequence graph')
    with np.load(f) as z:tokens=z['token'];actual_menu=z['ids'];edges=z['edges'];ec=z['bits']
    with np.load(obs/'current/menu.npz') as z:
        at={t:i for i,t in enumerate(z['token'])};ix=[at[t] for t in tokens]
        ids=z['ids'][ix];q=z['base'][ix].astype(float);original=z['chosen'][ix]
    np.testing.assert_array_equal(actual_menu,ids)
    p=obs/'strict-ec/menu-ec.npz'
    if read(p.parent/'PASS.json')['sha256']!=sha(p):raise ValueError('Changed reconstructed reference')
    with np.load(p) as z:
        at={t:i for i,t in enumerate(z['token'])};ix=[at[t] for t in tokens]
        np.testing.assert_array_equal(ids,z['ids'][ix]);request=z['ec'][ix];prior=z['previous_action_id'][ix]
    n=len(tokens);row=np.arange(n);baseline=q.argmax(1)
    np.testing.assert_array_equal(ids[row,baseline],original)
    picked={k:baseline.copy() for k in KEYS}
    penalty=BETA*np.log(.01)
    standalone=(q+np.where(request,0.,penalty)).argmax(1)
    picked['reconstructed-all']=standalone
    pending={int(i):(int(j),e) for e,(i,j) in enumerate(edges)};starts=set(range(n))-set(edges[:,1])
    visited=0;comparisons={'same_prior_id':0,'exact_and_reconstructed_equal_ec_bits':0,'identical_current_action':0,'prior_comparable':0}
    for root in sorted(starts):
        i=root
        while i in pending:
            j,e=pending[i];prev_base=baseline[i];prev_online=picked['actual-recurrent'][i]
            bits=np.unpackbits(ec[e].reshape(64,8)[prev_base]);online=np.unpackbits(ec[e].reshape(64,8)[prev_online])
            picked['reconstructed-common'][j]=standalone[j]
            picked['exact-base'][j]=(q[j]+np.where(bits,0.,penalty)).argmax()
            picked['actual-recurrent'][j]=(q[j]+np.where(online,0.,penalty)).argmax()
            if prior[j]>=0:
                comparisons['prior_comparable']+=1;comparisons['same_prior_id']+=int(prior[j]==ids[i,prev_base])
                comparisons['exact_and_reconstructed_equal_ec_bits']+=int(np.sum(bits==request[j]))
                comparisons['identical_current_action']+=int(picked['exact-base'][j]==standalone[j])
                if prior[j]==ids[i,prev_base] and np.any(bits!=request[j]):
                    raise ValueError('Same previous physical command gives different EC rows')
            visited+=1;i=j
    if visited!=len(edges):raise ValueError('Not all chronological transitions were consumed')
    for k in ('reconstructed-common','exact-base','actual-recurrent'):
        ix=list(starts);np.testing.assert_array_equal(picked[k][ix],baseline[ix])
    if not fixture:
        earlier=ROOT/'runs/metric-first-history-v1'/scope
        for k,old in [('base','base'),('actual-recurrent','online-constrained'),('reconstructed-all','request-metric-first')]:
            with np.load(earlier/(old+'.npz')) as z:
                look={t:i for i,t in enumerate(z['token'])};order=[look[t] for t in tokens]
                np.testing.assert_array_equal(ids[row,picked[k]],z['action_id'][order])
    out=OUT/('fixture' if fixture else scope);out.mkdir(exist_ok=True,parents=True)
    vocab=load_vocabulary();spec=[]
    for k in KEYS:
        actions=ids[row,picked[k]];dest=out/(k+'.npz');np.savez_compressed(dest,token=tokens,action_id=actions,poses=vocab[actions])
        spec.append({'name':k,'path':str(dest),'interval':.1,'sha256':sha(dest)})
    atomic_json(out/'policies.json',{'policies':spec})
    atomic_json(out/'PASS.json',{'status':'PASS','scope':scope,'fixture':fixture,'beta':BETA,'rows':n,'native_edges':visited,
         'common_roots':len(starts),'exact_vs_reconstructed':comparisons,'saved_predictions':sha(out/'policies.json'),
         'registration':sha(REG),'real_observed_graph':sha(f),'sensor_prior':sha(p)})
    print(scope,n,visited,comparisons,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);p.add_argument('--fixture',action='store_true');a=p.parse_args();run(a.scope,a.fixture)
