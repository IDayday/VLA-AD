"""Deploy both operating points selected in the original development registration for the spatial VLA."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import sys
import numpy as np
from agentinput_credit import INPUT
from agentinput_memory_edges import BASE as EDGES
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from tracking_geometry import load_vocabulary

SOURCE=ROOT/'evidence/credit_inertia/TUNE-dev-selection.json'
REG=ROOT/'notes/metric-first-history.md'
PRED=ROOT/'runs/metric-first-history-v1'


def decide(a):
    r=read(SOURCE)['selected']
    betas={k:(r[k]['constrained_beta'],r[k]['primary_beta']) for k in ('history-previous-vla','online-memory')}
    if betas!={'history-previous-vla':(.005,.01),'online-memory':(.01,.04)}:raise ValueError('Previously selected weights differ')
    c=INPUT/a.split/'current/menu.npz';s=INPUT/a.split/'strict-ec/menu-ec.npz';m=EDGES/a.split/'table.npz'
    if read(m.parent/'PASS.json')['digest']!=sha(m) or read(c.parent/'PASS.json')['menu_sha256']!=sha(c) or read(s.parent/'PASS.json')['status']!='PASS':
        raise ValueError('Unverified scheduler or sensor inputs')
    with np.load(c) as z:tok=z['token'];ids=z['ids'];q=z['base'].astype(float);zero=z['chosen']
    with np.load(s) as z:
        ix={t:i for i,t in enumerate(z['token'])};order=[ix[t] for t in tok];np.testing.assert_array_equal(ids,z['ids'][order]);mask=z['ec'][order]
    with np.load(m) as z:
        np.testing.assert_array_equal(tok,z['token']);np.testing.assert_array_equal(ids,z['ids']);edges=z['edges'];bits=z['bits']
    pos=q.argmax(1);np.testing.assert_array_equal(zero,ids[np.arange(len(tok)),pos])
    decisions={'base':zero}
    follow={int(a):(int(b),i) for i,(a,b) in enumerate(edges)};roots=sorted(set(range(len(tok)))-set(edges[:,1].tolist()))
    for k,beta in zip(('constrained','metric-first'),betas['history-previous-vla'],strict=True):
        take=(q+beta*np.log(.01+.99*mask)).argmax(1)
        decisions['request-'+k]=ids[np.arange(len(tok)),take]
    for k,beta in zip(('constrained','metric-first'),betas['online-memory'],strict=True):
        take=pos.copy();seen=0
        for start in roots:
            i=start
            while i in follow:
                j,e=follow[i];valid=np.unpackbits(bits[e].reshape(64,8)[take[i]])
                take[j]=(q[j]+beta*np.log(.01+.99*valid)).argmax();seen+=1;i=j
        if seen!=len(edges):raise ValueError('Incomplete true online traversal')
        decisions['online-'+k]=ids[np.arange(len(tok)),take]
    out=PRED/a.split;out.mkdir(parents=True,exist_ok=True);word=load_vocabulary();spec=[]
    for name,action in decisions.items():
        f=out/(name+'.npz');np.savez_compressed(f,token=tok,action_id=action,poses=word[action])
        spec.append({'name':name,'path':str(f),'interval':.1,'sha256':sha(f)})
    atomic_json(out/'policies.json',{'policies':spec})
    atomic_json(out/'PASS.json',{'status':'PASS','scope':a.split,'rows':len(tok),'weights':betas,'registered_at_sources':[sha(SOURCE),sha(REG)],
             'official_inputs':sha(c.parent/'PASS.json'),'strict_previous':sha(s),'online':sha(m)})


def assess(a):
    sys.path.insert(0,str(ROOT/'src/native'));import paired_native as pn
    scope={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[a.split]
    source=ROOT/'evidence/native/metric-first-history-v1'/a.split;accept=read(source/'PASS.json');output={}
    dest=ROOT/'results/metric-first-history-v1'/a.split;dest.mkdir(parents=True,exist_ok=True)
    opened=dest/'first-analysis.json'
    if not opened.exists():atomic_json(opened,{'utc':datetime.now(timezone.utc).isoformat(),'native':sha(source/'PASS.json'),'registration':sha(REG)})
    names=['base','request-constrained','request-metric-first','online-constrained','online-metric-first']
    for v in accept['versions']:
        ds,tok,cases,group,sess,roster=pn.cohort(scope,v);fields=pn.score.V1_FIELDS if v=='v1.1' else pn.score.V2_FIELDS
        if group is None:units=[sess[t] for t in tok];targets=list(fields)
        else:
            from navhard_recording_clusters import parents
            units=[r['session'] for r in parents()[4]];targets=[*fields,'stage_one','stage_two']
        arrays={s['name']:pn.decode(s,tok,cases,group,fields) for s in pn.native_rows(source/v,names,ds,v,tok)}
        scores={n:float(x[:,targets.index('score')].mean()) for n,x in arrays.items()};pairs={}
        for n,b in [(n,'base') for n in names if n!='base']+[('request-metric-first','request-constrained'),('online-metric-first','online-constrained'),('request-metric-first','online-metric-first')]:
            vals=pn.contrasts([arrays[n]],[arrays[b]],units,targets,4000,20261202)
            pairs[n+'__'+b]={t:{('control' if z=='IL' else 'control_each_stream' if z=='IL_each_stream' else z):f for z,f in d.items()} for t,d in vals.items()}
        output[v]={'individual_scores':scores,'paired':pairs,'source_recordings':len(set(units)),'observations':len(tok),'roster':roster}
        print(a.split,v,{k:round(100*w,3) for k,w in scores.items()},flush=True)
    atomic_json(dest/'summary.json',{'status':'PASS','scope':a.split,'results':output,'native':sha(source/'PASS.json'),'operating_points':sha(SOURCE)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('predict','report'));p.add_argument('--split',required=True);a=p.parse_args()
    decide(a) if a.phase=='predict' else assess(a)
