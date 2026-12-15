"""Check the single-request head shape on every differing development action and deterministic controls."""
from pathlib import Path
import numpy as np
import torch
from residual_panel import ROOT,read,sha
from pack_labels import atomic_json
from credit_inertia_agentinput_export import load_request,requests
from standard_driving_agent import FourFrameDrivingAgent


def run():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    agent=FourFrameDrivingAgent(runtime=ROOT/'cache/standalone-width-check');agent.initialize()
    record={}
    for scope in ('TRAIN-audit','TUNE-dev'):
        packet=ROOT/'runs/standalone-agent-v1'/scope;d=read(packet/'PASS.json');changed=set(d['changed_tokens'])
        ref=ROOT/'cache/agentinput-inertia-v1'/scope
        with np.load(ref/'predictions/history-previous-vla.npz') as z:reference=dict(zip(z['token'],z['action_id'],strict=True))
        with np.load(packet/'standalone.npz') as z:observed=dict(zip(z['token'],z['action_id'],strict=True))
        mapping={};counts={};metadata={r['token']:r for r in requests(scope)}
        for f in sorted((ref/'current').glob('rank-*/menu.npz')):
            with np.load(f) as z:tokens=z['token']
            for i,t in enumerate(tokens):
                w=min(16,len(tokens)-16*(i//16));mapping[t]=w
                counts.setdefault(w,[0,0]);counts[w][0]+=1;counts[w][1]+=int(t in changed)
        samples=sorted(changed)
        for width in {mapping[t] for t in changed}:
            same=[t for t in sorted(mapping) if t not in changed and mapping[t]==width]
            samples.extend(same[:sum(mapping[t]==width for t in changed)])
        rows=[]
        for t in samples:
            inp,_=load_request(metadata[t]);width=mapping[t]
            replay={}
            for w in dict.fromkeys([16,width,1]):
                agent.head_rows=w
                replay[w]=agent.command(inp)
            if replay[16]!=int(observed[t]):raise ValueError('Fixed-width replay drift')
            rows.append({'token':t,'changed':t in changed,'old_width':width,'original':int(reference[t]),
                         'fixed_width16':replay[16],'width1':replay[1],'matched_width':replay[width]})
        record[scope]={'by_original_width_n_and_differences':counts,'test_rows':rows,'frozen':sha(packet/'PASS.json'),
                     'matched_width_recovers':sum(r['original']==r['matched_width'] for r in rows),'checked':len(rows)}
    out=ROOT/'evidence/standalone-width-audit.json'
    atomic_json(out,{'status':'PASS','results':record,'implementation':sha(ROOT/'src/standard_driving_agent.py'),
              'selection':'all differing requests and same-width non-differing requests, observed images only'})
    print([(k,v['matched_width_recovers'],v['checked']) for k,v in record.items()],flush=True)


if __name__=='__main__':run()
