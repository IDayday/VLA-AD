"""Compare active candidate evaluation with a full 64-way decision for every official benchmark request."""
import argparse
from pathlib import Path
import numpy as np
from lazy_inertia import select,selfcheck
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha


def verify(scope):
    pred=ROOT/'runs/metric-first-history-v1'/scope
    if read(pred/'PASS.json')['status']!='PASS':raise ValueError('Missing original full-policy predictions')
    src=ROOT/'cache/agentinput-inertia-v1'/scope
    with np.load(src/'current/menu.npz') as z:tokens=z['token'];ids=z['ids'];q=z['base']
    with np.load(src/'strict-ec/menu-ec.npz') as z:
        ix={t:i for i,t in enumerate(z['token'])};order=[ix[t] for t in tokens]
        np.testing.assert_array_equal(ids,z['ids'][order]);request=z['ec'][order];prior=z['has_reference'][order]
    graph=ROOT/'cache/agentinput-memory-edges-v1'/scope/'table.npz'
    if read(graph.parent/'PASS.json')['digest']!=sha(graph):raise ValueError('Chronological graph is unverified')
    with np.load(graph) as z:
        np.testing.assert_array_equal(ids,z['ids']);np.testing.assert_array_equal(tokens,z['token'])
        edges=z['edges'];packed=z['bits']
    following={int(i):(int(j),e) for e,(i,j) in enumerate(edges)};roots=sorted(set(range(len(ids)))-set(edges[:,1]))
    out={}
    for protocol,betas in [('request',(.005,.01)),('online',(.01,.04))]:
        for name,beta in zip(('constrained','metric-first'),betas,strict=True):
            action=q.argmax(1);counts=np.zeros(len(ids),dtype=int)
            if protocol=='request':
                for j in range(len(ids)):
                    if prior[j]:action[j],counts[j]=select(q[j],beta,lambda slots:request[j,slots])
            else:
                visited=0
                for i in roots:
                    while i in following:
                        j,e=following[i];row=np.unpackbits(packed[e].reshape(64,8)[action[i]])
                        action[j],counts[j]=select(q[j],beta,lambda slots:row[slots]);i=j;visited+=1
                if visited!=len(edges):raise ValueError('Not all real branches were traversed')
            code=protocol+'-'+name
            with np.load(pred/(code+'.npz')) as z:
                np.testing.assert_array_equal(z['token'],tokens)
                np.testing.assert_array_equal(z['action_id'],ids[np.arange(len(ids)),action])
            focus=prior if protocol=='request' else np.isin(np.arange(len(ids)),edges[:,1])
            out[code]={'strength':beta,'action_agreement':len(ids),'histories_available':int(focus.sum()),
                       'queries_mean_given_history':float(counts[focus].mean()),'queries_p95_given_history':float(np.quantile(counts[focus],.95)),
                       'history_skipped_by_margin':float((counts[focus]==0).mean())}
    d=ROOT/'results/lazy-equivalence-v1';d.mkdir(exist_ok=True,parents=True)
    atomic_json(d/(scope+'.json'),{'status':'PASS','scope':scope,'observations':len(ids),'original_predictions':sha(pred/'PASS.json'),
                 'true_compatibilities':sha(graph),'tie_validation':selfcheck(),'results':out})
    print(scope,len(ids),[(n,v['queries_mean_given_history']) for n,v in out.items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);a=p.parse_args();verify(a.scope)
