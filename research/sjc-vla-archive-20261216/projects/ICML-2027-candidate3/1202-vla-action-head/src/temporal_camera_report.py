"""Compare preregistered temporal image samplers, paired by source recording."""
import sys
from residual_panel import ROOT,sha
from pack_labels import atomic_json
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn

source=ROOT/'evidence/native/temporal-20k-dev-v1'
target=ROOT/'results/temporal-camera-dev-v1.json'
out={}
for v in ('v1.1','v2.2'):
    split,tokens,cases,group,sessions,provenance=pn.cohort('tune-dev',v)
    fields=pn.score.V1_FIELDS if v=='v1.1' else pn.score.V2_FIELDS
    rosters={}
    for geom in ('current','global','pixel','world'):
        raw=pn.native_rows(source/v,[f'temporal-{geom}-s{seed}' for seed in (1202,1203,1204)],split,v,tokens)
        rosters[geom]=[pn.decode(r,tokens,cases,group,fields) for r in raw]
    comparisons={}
    for x,y in [('world','current'),('world','global'),('world','pixel'),('global','current'),('pixel','current')]:
        a=pn.contrasts(rosters[x],rosters[y],[sessions[t] for t in tokens],fields,4000,20261202)
        comparisons[x+'__'+y]={k:{('control' if i=='IL' else 'control_each_stream' if i=='IL_each_stream' else i):val
                                  for i,val in m.items()} for k,m in a.items()}
    out[v]=comparisons
    print(v,[(k,round(100*r['score']['difference'],3),[round(100*d,3) for d in r['score']['ci95']]) for k,r in comparisons.items()],flush=True)
atomic_json(target,{'status':'PASS','stage':'TUNE-dev','training':'20k','observations':len(tokens),
    'recordings':len(set(sessions[t] for t in tokens)),'paired_seeds':[1202,1203,1204],'results':out,
    'source':sha(source/'PASS.json')})
