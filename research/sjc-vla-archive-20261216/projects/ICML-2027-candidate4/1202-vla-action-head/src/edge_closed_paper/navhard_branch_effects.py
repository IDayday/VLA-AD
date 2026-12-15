"""Account for both the policy-specific branch weights and measured returns in linked ePDMS."""
import argparse
import csv
import gzip
from hashlib import file_digest
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
import yaml

TASK=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TASK/'src'))
from score_navsim import BINDING,HARD_MAPPING,V2_ROOT,load_cohort,load_mapping

ROOT=TASK/'runtime/edge-target-explore'
DEST=TASK/'results/evening-scorecard/closed-deployment'
GATES=('no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance')
WEIGHTED=('ego_progress','time_to_collision_within_bound','lane_keeping','history_comfort','two_frame_extended_comfort')
PRIMARY='v2-e40-a00'
COMPARISONS=[('human-v2-e40-a17',PRIMARY),('human-v2-e40-a33',PRIMARY),(PRIMARY,'six-hard-mean'),(PRIMARY,'proposal-ensemble-se2-mean')]
SCORER=V2_ROOT/'vendor/navsim_v2/navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def contributions(left,right,weight):
    g0,g1=right['gates'],left['gates']
    w0,w1=right['weighted'],left['weighted']
    m0,m1=w0@weight,w1@weight
    prod0,prod1=g0.prod(1),g1.prod(1)
    share=np.zeros_like(g0)
    for order in permutations(range(len(GATES))):
        mixture=g0.copy()
        for i in order:
            start=mixture.prod(1)
            mixture[:,i]=g1[:,i]
            share[:,i]+=mixture.prod(1)-start
    share/=24
    parts=np.column_stack((share*((m0+m1)/2)[:,None],
                           (w1-w0)*(weight[None,:])*((prod0+prod1)/2)[:,None]))
    if not np.allclose(parts.sum(1),left['score']-right['score'],rtol=0,atol=1e-12):
        raise ValueError('The per-request safety gates and weighted terms do not reconstruct the measured score change')
    return parts


def main(extended=False):
    comparisons=COMPARISONS
    output_name='navhard-branch-effects'
    if extended:
        extra=['human-v2-e40-a08','human-v2-e40-r25','human-v2-e40-r75','human-v2-e40-endpoint-fixed']
        comparisons=[(arm,PRIMARY) for arm in extra]+[(extra[-1],'human-v2-e40-a33'),(PRIMARY,'v2-score-only-six-mean')]
        output_name='navhard-bounded-branch-effects'
    original=read(ROOT/'human-v2-reactive-transfer/paired-three-native-protocols.json')
    cohort=load_cohort(BINDING.read_bytes(),'NAVHARD')
    mapping=load_mapping(HARD_MAPPING.read_bytes(),cohort,cohort)
    names=sorted(cohort)
    index={t:i for i,t in enumerate(names)}
    cfg=yaml.safe_load(SCORER.read_text())['config']
    weight=np.array([cfg[k+'_weight'] for k in ('progress','ttc','lane_keeping','history_comfort','two_frame_extended_comfort')])
    weight/=weight.sum()
    aggregator=V2_ROOT/'vendor/navsim_v2/navsim/planning/simulation/planner/pdm_planner/scoring/scene_aggregator.py'
    arms={k:TASK/v['navhard']['path'] for k,v in original['all_prediction_receipts'].items()
          if k in {arm for pair in comparisons for arm in pair}}
    if extended:
        bounded=read(ROOT/'human-b-bounded-interpolation/accepted.json')['all_signed_native']
        arms.update({k:TASK/bounded[k]['navhard']['native']['path'] for k in (*extra[:3],'v2-score-only-six-mean')})
        special=read(ROOT/'human-b-endpoint-control/accepted.json')['fully_observed_native_metrics'][extra[-1]]
        arms[extra[-1]]=TASK/special['navhard']['native']['path']
    else:
        arms['six-hard-mean']=ROOT/'navhard-b-control-decomposition/native/complete.json'
    numeric={};sources={};catalog={}
    for arm,path in arms.items():
        stamp=read(path)
        assert (stamp['scenes'],stamp['groups'],stamp['hard_mapping_sha256'])==(5912,225,digest(HARD_MAPPING))
        fn=path.parent/arm/'per-scene.csv.gz'
        sample=stamp['models'][arm]
        checksum=digest(fn)
        assert checksum==sample['files_sha256'][fn.name]
        with gzip.open(fn,'rt') as f:
            rows={r['token']:r for r in csv.DictReader(f)}
        assert set(rows)==set(names)
        def matrix(cols):
            return np.asarray([[float(rows[t][k]) for k in cols] for t in names])
        g,m=matrix(GATES),matrix(WEIGHTED)
        score=matrix(['score'])[:,0];w=matrix(['weight'])[:,0]
        if not np.allclose(g.prod(1)*(m@weight),score,atol=1e-12,rtol=0):
            raise ValueError('The official component formula differs from a measured return')
        numeric[arm]={'gates':g,'weighted':m,'score':score,'weight':w}
        catalog[arm]={k:sample[k] for k in ('value','stage1','stage2')}
        sources[arm]={'per_request':str(fn.relative_to(TASK)),'sha256':checksum,'complete':digest(path)}
    groups=[]
    for first,branches in mapping.items():
        follow=tuple(tuple(index[t] for t in column) for column in zip(*branches,strict=True))
        groups.append((first[0],rows[first[0]]['log_name'].rsplit('_',2)[0],[index[t] for t in first],follow))
    logs,recording,counts=np.unique([r[1] for r in groups],return_inverse=True,return_counts=True)
    assert len(logs)==34
    draws=np.random.default_rng(271834).multinomial(34,np.full(34,1/34),size=10000)
    columns=('overall','first_stage_return','followup_return_same_weights','followup_weight_change',
             'stage2','stage2_return_only','stage2_weight_only','reallocated_followup_weight',*GATES,*WEIGHTED)
    results={};archive=[]
    for left,right in comparisons:
        a,b=numeric[left],numeric[right]
        components=contributions(a,b,weight)
        values=[]
        for token,log,parents,follow in groups:
            one=[]
            for parent,children in zip(parents,follow,strict=True):
                ids=np.array(children)
                wa=a['weight'][ids];wb=b['weight'][ids]
                if wa.sum()<=0 or wb.sum()<=0:
                    raise ValueError('No native conditional weights in a follow-up set')
                pa,pb=wa/wa.sum(),wb/wb.sum()
                ra,rb=a['score'][ids],b['score'][ids]
                va,vb=pa@ra,pb@rb
                fa,fb=a['score'][parent],b['score'][parent]
                fbar,pbar=(fa+fb)/2,(pa+pb)/2
                dr=pbar@(ra-rb)
                dw=(pa-pb)@((ra+rb)/2)
                first=(fa-fb)*(va+vb)/2
                total=fa*va-fb*vb
                factors=fbar*(pbar@components[ids])
                if abs(dr+dw-(va-vb))>1e-12 or abs(total-first-fbar*(dr+dw))>1e-12 or abs(factors.sum()-fbar*dr)>1e-12:
                    raise ValueError('Linked-stage score attribution lost a measured effect')
                one.append([total,first,fbar*dr,fbar*dw,va-vb,dr,dw,np.abs(pa-pb).sum()/2,*factors])
            item=np.mean(one,axis=0)*100
            values.append(item)
            archive.append({'left':left,'right':right,'group':token,'recording':log,**dict(zip(columns,item,strict=True))})
        values=np.asarray(values)
        totals=np.column_stack([np.bincount(recording,weights=x) for x in values.T])
        estimates=(draws@totals)/(draws@counts)[:,None]
        summary={k:{'difference':float(x),'ci95':bounds.tolist()} for k,x,bounds in
                 zip(columns,values.mean(0),np.quantile(estimates,[.025,.975],axis=0).T,strict=True)}
        for idx,official in [('overall','value'),('stage2','stage2')]:
            assert abs(summary[idx]['difference']-(catalog[left][official]-catalog[right][official]))<1e-8
        results[left+' minus '+right]=summary
    sheet=DEST/(output_name+'.csv')
    with sheet.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=archive[0].keys())
        writer.writeheader();writer.writerows(archive)
    proof={'scope':'Paired accounting for the official 225 linked groups using each policy own normalized follow-up weights. No interpolated model or counterfactual trajectory is scored as an observed deployment.',
           'columns':'First-stage return, follow-up returns at symmetric weights, and changed follow-up weights add to the total linked score difference. Four gate contributions and five weighted terms add to the follow-up return contribution. Reallocated follow-up weight is total variation in percentage points.',
           'requests':len(names),'groups':len(groups),'recordings':len(logs),'bootstrap_draws':10000,'seed':271834,
           'mapping_sha256':digest(HARD_MAPPING),'scorer_yaml_sha256':digest(SCORER),'branch_weight_implementation_sha256':digest(aggregator),'official':catalog,'source':sources,
           'paired_group_table_sha256':digest(sheet),'decomposition':results}
    (DEST/(output_name+'.json')).write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')
    for k,r in results.items():
        print(k,[(n,round(r[n]['difference'],3),np.round(r[n]['ci95'],3).tolist()) for n in columns[:8]])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended',action='store_true')
    main(parser.parse_args().extended)
