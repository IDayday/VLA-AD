"""Explain a released policy gain by independently changing its scored current and preceding commands."""
import argparse
from collections import defaultdict
import sys
import numpy as np
import pandas as pd
from credit_inertia_select import GATES,no_ec
from history_sync_screen import summarize
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from tracking_geometry import activate_runtime

sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn
import score_many as many

EC='two_frame_extended_comfort'
REG=ROOT/'notes/history-outcome-attribution.md'


def location(scope,protocol):
    if protocol=='raw':
        release=ROOT/'evidence/credit_inertia'/('opened-'+scope+'.json')
        source=ROOT/'evidence/native/credit_inertia-formal'/scope/'v2.2'
        names=('base','history-previous-vla','online-memory')
    else:
        release=ROOT/'results/metric-first-history-v1'/scope/'summary.json'
        source=ROOT/'evidence/native/metric-first-history-v1'/scope/'v2.2'
        names=('base','request-constrained','online-constrained','request-metric-first','online-metric-first')
    if read(release)['status']!='PASS':raise ValueError('Arm outcomes have to be released first')
    return release,source,names


def raw_states(path,tokens,names):
    seal=read(path/'seal.json');digest=sha(path/'seal.json');idx={k['name']:i for i,k in enumerate(seal['policies'])}
    collected=defaultdict(dict);meta={}
    for s in range(seal['shards']):
        if read(path/f'shard-{s:04d}'/'complete.json')['seal_sha256']!=digest:raise ValueError('Shard verification failed')
        for block,ii in many.blocks(tokens,seal['shards'],s,seal['block']):
            rows,_=many.accepted(path,s,block,digest,[tokens[j] for j in ii],raw=True)
            for t,records,entries in rows:
                x=records[0];meta[t]={m:x[m] for m in ('token','log_name','start_time','frame_type')}
                for n in names:
                    score_i,_=entries[idx[n]]
                    collected[n][t]=np.asarray(records[score_i]['ego_simulated_states'])
    if set(meta)!=set(tokens):raise ValueError('Incomplete native state population')
    return {n:np.stack([v[t] for t in tokens]) for n,v in collected.items()},pd.DataFrame([meta[t] for t in tokens])


def main(scope,protocol):
    release,src,names=location(scope,protocol)
    activate_runtime('v2.2',ROOT/'cache/native/runtime')
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
    key={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest'}[scope]
    split,tok,cases,mapping,sessions,_=pn.cohort(key,'v2.2')
    if mapping is not None:raise ValueError('This decomposition is for the single-stage score')
    ordered=read(src/'seal.json')['tokens']
    if len(ordered)!=len(set(ordered)) or set(ordered)!=set(tok):raise ValueError('Native source membership differs')
    sessions=np.asarray([sessions[t] for t in ordered]);ix={t:i for i,t in enumerate(ordered)}
    states,metadata=raw_states(src,ordered,names)
    frames={}
    for r in pn.native_rows(src,names,split,'v2.2',tok):
        pn.verify(r)
        frames[r['name']]=pd.read_csv(r['path']).set_index('token').loc[ordered]
    prev=infer_start_adjacent_mapping(metadata);clock=metadata.start_time.to_numpy()
    groups=defaultdict(list)
    for now,old in prev.items():
        a,b=ix[old],ix[now];gap=clock[b]-clock[a]
        if not 0<gap<.55:raise ValueError('Impossible reference-to-current overlap')
        groups[round(gap/.1)].append((a,b))
    now_ids=np.asarray([ix[n] for n in prev]);old_ids=np.asarray([ix[p] for p in prev.values()])
    covered=np.zeros(len(ordered),bool);covered[now_ids]=True
    def mix(old,now):
        scalar=no_ec(frames[now]);gate=frames[now][list(GATES)].prod(axis=1).to_numpy()
        ec=np.full(len(ordered),np.nan)
        for overlap,pairs in groups.items():
            for j in range(0,len(pairs),384):
                a,b=np.array(pairs[j:j+384]).T
                prior=states[old][a,overlap:];current=states[now][b,:-overlap]
                times=np.arange(current.shape[1])*.1
                ec[b]=ego_is_two_frame_extended_comfort(current,prior,times)
        total=scalar.copy();total[covered]=.875*scalar[covered]+.125*gate[covered]*ec[covered]
        if old==now:
            np.testing.assert_allclose(ec,frames[now][EC],rtol=0,atol=0,equal_nan=True)
            np.testing.assert_allclose(total,frames[now].score,rtol=0,atol=2e-12)
        return total
    baseline=names[0];r00=mix(baseline,baseline);results={}
    for n in names[1:]:
        r01=mix(baseline,n);r10=mix(n,baseline);r11=mix(n,n)
        curr=r01-r00;past=r10-r00;interaction=r11-r01-r10+r00
        np.testing.assert_allclose(curr+past+interaction,r11-r00,rtol=0,atol=1e-14)
        deltas={'total':r11-r00,'current_alone':curr,'previous_alone':past,'interaction':interaction,
                'current_average_order':curr+.5*interaction,'previous_average_order':past+.5*interaction,
                'no_ec_score':no_ec(frames[n])-no_ec(frames[baseline])}
        changed=(frames[n].action_id!=frames[baseline].action_id).to_numpy()
        ca,pa=changed[now_ids],changed[old_ids]
        ab={name:int(np.sum(mask)) for name,mask in [('neither',~ca&~pa),('current_only',ca&~pa),('previous_only',~ca&pa),('both',ca&pa)]}
        results[n]={'effects':{m:summarize(y,sessions) for m,y in deltas.items()},
                    'changed_among_native_edges':ab,'base':float(r00.mean()),'self':float(r11.mean()),
                    'hybrid_base_previous':float(r01.mean()),'hybrid_base_current':float(r10.mean())}
    target=ROOT/'results/history-outcome-attribution-v1';target.mkdir(exist_ok=True,parents=True)
    atomic_json(target/(protocol+'-'+scope+'.json'),{'status':'PASS','observations':len(ordered),'native_edges':len(prev),
            'source_recordings':len(set(sessions)),'protocol':protocol,'scope':scope,'agreement':'all official diagonal EC bits exact; all native scores absolute error <=2e-12',
            'source':sha(release),'seal':sha(src/'seal.json'),'registration':sha(REG),'results':results})
    print(scope,protocol,len(ordered),len(prev),{n:[round(100*x['effects'][q]['mean'],3) for q in ('current_alone','previous_alone','interaction','total')] for n,x in results.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);p.add_argument('--protocol',choices=('raw','standard'),required=True)
    a=p.parse_args();main(a.scope,a.protocol)
