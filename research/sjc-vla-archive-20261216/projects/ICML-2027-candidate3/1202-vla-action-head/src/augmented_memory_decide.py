"""Apply the same unretuned physical history penalties after each frozen co-training recipe."""
import argparse
from pathlib import Path
import numpy as np
from agentinput_credit import INPUT
from agentinput_memory_edges import BASE as EDGES
from augmented_memory_scores import BASE,NAMES
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from tracking_geometry import load_vocabulary


def online(score,edge,bits):
    n=len(score);pos=score.argmax(1);indegree=np.zeros(n,np.int8);indegree[edge[:,1]]=1
    lookup={int(i):(int(j),k) for k,(i,j) in enumerate(edge)}
    used=0
    for start in np.flatnonzero(indegree==0):
        i=int(start)
        while i in lookup:
            j,k=lookup[i];row=np.unpackbits(bits[k].reshape(64,8)[pos[i]])
            pos[j]=(score[j].astype(float)+.01*np.log(.01+.99*row)).argmax()
            used+=1;i=j
    if used!=len(edge):raise ValueError('Cycle or missing chronological emissions')
    return pos


def main(a):
    q=BASE/a.scale/a.split/'scores';f=q/'scores.npz'
    if sha(f)!=read(q/'PASS.json')['sha256']:raise ValueError('Unverified augmented VLA scores')
    with np.load(f) as z:tok=z['token'];ids=z['ids'];names=z['name'].tolist();scores=z['score']
    if names!=['base',*NAMES]:raise ValueError('Unexpected trained heads')
    e=EDGES/a.split
    if sha(e/'table.npz')!=read(e/'PASS.json')['digest']:raise ValueError('Invalid online motion cache')
    with np.load(e/'table.npz') as v:
        np.testing.assert_array_equal(tok,v['token']);np.testing.assert_array_equal(ids,v['ids'])
        edge=v['edges'];bits=v['bits']
    m=INPUT/a.split/'strict-ec';mp=m/'menu-ec.npz'
    if read(m/'PASS.json')['status']!='PASS':raise ValueError('Missing standard-API previous plan mask')
    with np.load(mp) as v:
        lookup={t:i for i,t in enumerate(v['token'])};where=[lookup[t] for t in tok]
        np.testing.assert_array_equal(ids,v['ids'][where]);mask=v['ec'][where];good=v['has_reference'][where]
        if not mask[~good].all():raise ValueError('Missing references must have no effect on ranking')
    dest=ROOT/f'runs/augmented-memory-{a.scale}-v1'/a.split;dest.mkdir(parents=True,exist_ok=True)
    words=load_vocabulary();spec=[];ix=np.arange(len(tok))
    for k,n in enumerate(names):
        q=scores[k];p=q.argmax(1);strict=(q.astype(float)+.005*np.log(.01+.99*mask)).argmax(1)
        carry=online(q,edge,bits)
        for protocol,chosen in [('none',p),('request',strict),('online',carry)]:
            name='am-'+n+'-'+protocol
            path=dest/(name+'.npz');tmp=path.with_suffix('.pending.npz');act=ids[ix,chosen].astype(np.int16)
            np.savez_compressed(tmp,token=tok,action_id=act,poses=words[act]);tmp.replace(path)
            spec.append({'name':name,'path':str(path),'interval':.1,'sha256':sha(path)})
    atomic_json(dest/'policies.json',{'policies':spec})
    atomic_json(dest/'PASS.json',{'status':'PASS','scale':a.scale,'split':a.split,'rows':len(tok),'policies':len(spec),'native_outcomes_read':False,
                 'scores':sha(f),'strict_mask':sha(mp),'online_table':sha(e/'table.npz'),'edges':len(edge)})
    print(a.scale,a.split,len(tok),len(spec),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scale',required=True,choices=('small','full'));p.add_argument('--split',required=True);main(p.parse_args())
