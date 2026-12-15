"""Describe source-wise route, safety and actual low-speed decisions on the fixed panel."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from hug_search import ROOT, RUNTIME, PRIMARY, REFERENCE, CONTROL, episode, read, digest, unchanged


def measured_motion(trace):
    if not trace.is_file():
        return None
    steps=read(trace)['steps']; u=np.asarray([r['aux'][16] for r in steps])
    if not len(u) or not np.isfinite(u).all():
        raise ValueError('Invalid measured HUGSIM speeds')
    slow=np.abs(u)<.5
    transitions=np.diff(np.r_[False,slow,False].astype(np.int8)); start=np.flatnonzero(transitions==1); end=np.flatnonzero(transitions==-1)
    long=end-start>=8
    resumed=[bool((u[j:j+4]>.5).all()) if j+4<=len(u) else False for j in end[long]]
    return {'executed_steps':len(u),'low_rate':float(slow.mean()),'reverse_rate':float((u<-.1).mean()),
            'sustained_low_intervals':int(long.sum()),'resumed_forward_intervals':sum(resumed),'trace':digest(trace)}


def main():
    selected=ROOT/'hug-panel-selection.json'; enrollment=ROOT/'hug-panel-enrollment.json'; lock=read(enrollment); fix=read(selected)
    master=read(ROOT/'hug-panel.json'); frozen={r['scenario_id']:r for r in master['scenes']}
    if set(fix['scenes'])!=set(frozen):raise ValueError('This is not the fixed 16-case cross-source panel')
    direct=[*REFERENCE,'expert']; learned=['target-'+a for a in [*lock['candidates'],CONTROL]]
    modes={k:'full' for k in direct}; modes.update({k:'gate' for k in learned})
    rows={}; by_source=defaultdict(list)
    for key in fix['scenes']:
        source=frozen[key]['dataset']; by_source[source].append(key); results={}; init=set()
        for head,profile in modes.items():
            base=RUNTIME/head/profile
            official=base/'complete.json'
            if head in fix['scores'] and digest(official)!=fix['scores'][head]['native_receipt']:
                raise ValueError('Changed paired full or panel receipt')
            where=base/'episodes'/head/key; token,x=episode(where/'accepted.json')
            if token!=key:raise ValueError('Changed paired input roster')
            init.add((x['first'],x['scenario'],x['seed'],x['reconstruction']))
            results[head]={'first_identity':x['first'],'scores':x['metrics'],'observed_motion':measured_motion(where/'EDGE_TRACE.json')}
        if len(init)!=1:raise ValueError('Actual initial observations differ across the fixed panel')
        rows[key]={'source':source,'difficulty':frozen[key]['mode'],'outcomes':results}
    if len(by_source)!=4:raise ValueError('Missing one of the fixed panel sources')
    summary={}
    for source,keys in by_source.items():
        policy={}
        for name in modes:
            x=[rows[k]['outcomes'][name] for k in keys]; means={c:float(np.mean([r['scores'][c] for r in x])) for c in x[0]['scores']}
            m=[r['observed_motion'] for r in x if r['observed_motion'] is not None]
            actual={'episodes_with_traces':len(m)}
            if m:
                actual.update({q:float(np.mean([s[q] for s in m])) for q in ('low_rate','reverse_rate')})
                actual.update({q:sum(s[q] for s in m) for q in ('sustained_low_intervals','resumed_forward_intervals')})
            adjusted={}
            for ref in (PRIMARY,'expert'):
                y=[rows[k]['outcomes'][ref]['scores'] for k in keys]
                terms=[]
                for a,b in zip((r['scores'] for r in x),y,strict=True):
                    route=.5*(a['rc']-b['rc'])*(a['pdms']+b['pdms'])
                    quality=.5*(a['pdms']-b['pdms'])*(a['rc']+b['rc'])
                    hd=a['hdscore']-b['hdscore']
                    if abs(route+quality-hd)>1e-7:raise ValueError('Native HD product does not match its stated factors')
                    terms.append((hd,route,quality))
                adjusted[ref]=dict(zip(('hd','route_term','motion_quality_term'),np.mean(terms,axis=0).tolist(),strict=True))
            policy[name]={'mean':means,'actual':actual,'difference_vs':adjusted}
        summary[source]={'episodes':len(keys),'arms':policy}
    dest=ROOT/'hug-panel-source-audit.json'
    unchanged(dest,{'scope':'descriptive audit of fixed per-source real panel, no policy or threshold selection',
                     'selection':digest(selected),'rows':rows,'sources':summary})
    print({s:{k:v['mean']['hdscore'] for k,v in r['arms'].items()} for s,r in summary.items()},flush=True)


if __name__=='__main__':main()
