"""Pre-registered third-sibling risk prediction, with whole recordings and one planner family held out."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]
RESERVED='independent-dictionary'


def wrap(x):
    return np.arctan2(np.sin(x),np.cos(x))


def eligibility(z):
    g=z['geometry']
    # The flat input order is fixed before scoring: three PDM siblings per parent.
    parent=z['origin'].reshape(-1,3)
    if not np.all(parent==parent[:,:1]):raise ValueError('Lost the pre-registered sibling order')
    n=g.reshape(-1,3,g.shape[-1])
    normals=n[:,:,5:7];points=n[:,:,3:5];speeds=z['aux'][:,16].reshape(-1,3)
    c0=z['margin'][:,:,0]
    if not np.allclose(c0,c0[:,:1],atol=1.e-5,rtol=0):
        raise ValueError('An issued action changed the initial footprint')
    c=c0[:,0].reshape(-1,3)
    pairs=[(0,1),(0,2),(1,2)]
    tests={
        'clock':np.ptp(z['time_us'].reshape(-1,3),axis=1)<=50000,
        'same_normal':np.logical_and.reduce([(normals[:,i]*normals[:,j]).sum(-1)>=.9 for i,j in pairs]),
        'nearby_edge':np.logical_and.reduce([np.linalg.norm(points[:,i]-points[:,j],axis=-1)<=10 for i,j in pairs]),
        'speed':np.ptp(speeds,axis=1)<=4,
        'probe_clearance_separation':(np.abs(c[:,0]-c[:,1])>=.25)&(np.abs(c[:,0]-c[:,1])<=4),
        'third_clearance_range':(np.abs(c[:,0]-c[:,2])<=4)&(np.abs(c[:,1]-c[:,2])<=4),
        'near_edge':np.minimum(c[:,0],c[:,1])<=5}
    eligible=np.logical_and.reduce(list(tests.values()))
    return parent[:,0],eligible,tests


def features(z):
    primary,eligible,tests=eligibility(z)
    n=len(primary);h=len(z['policy'])
    g=z['geometry'];aux=z['aux']
    all_pos=z['se2'][:,:,:3] # Initial, 0.5s and 1s only. The third observation's action is never an input.
    margin=z['margin'][:,:,:3]
    normal=g[:,None,5:7]
    init=np.column_stack([margin[:,0,0],g[:,7],g[:,13],np.sin(g[:,2]-g[:,14]),np.cos(g[:,2]-g[:,14]),
             np.cos(g[:,2])*g[:,5]+np.sin(g[:,2])*g[:,6],aux[:,16:20],
             aux[:,12:16],z['nearest_obstacle_m'].clip(0,60)])
    initial=np.broadcast_to(init[:,None],(len(g),h,init.shape[1]))
    xy=all_pos[:,:,1:,:2]-all_pos[:,:,:1,:2]
    proj=(xy*normal[:,:,None,:]).sum(-1)
    rotation=wrap(all_pos[:,:,1:,2]-all_pos[:,:,:1,2])
    probes=np.concatenate([initial,margin[:,:,1:],margin[:,:,1:]-margin[:,:,:1],proj,
                           np.linalg.norm(xy,axis=-1),rotation],axis=-1).reshape(n,3,h,-1)
    ca=margin.reshape(n,3,h,3)[:,0]
    cb=margin.reshape(n,3,h,3)[:,1]
    cc=margin.reshape(n,3,h,3)[:,2,:,0]
    den=cb[:,:,0]-ca[:,:,0];den=np.where(np.abs(den)<1.e-8,1.,den)
    low=(ca[:,:,0]<=cb[:,:,0])[:,:,None]
    a=np.where(low,probes[:,0],probes[:,1])
    b=np.where(low,probes[:,1],probes[:,0])
    c=initial.reshape(n,3,h,-1)[:,2]
    base=np.concatenate([c,a,b,np.abs(a-b),np.minimum(a,b),np.maximum(a,b)],axis=-1)
    def response(left,right):
        ratio=(right-left)/den[:,:,None]
        predicted=left+(cc-ca[:,:,0])[:,:,None]*ratio
        return np.concatenate([ratio,np.maximum(ratio-1,0),predicted],axis=-1)
    raw=response(ca[:,:,1:],cb[:,:,1:])
    # Randomize the pairing for half the parents without revealing the shuffle coin.
    # Always swapping two responses would just produce the invertible slope 2-r.
    mix=np.array([hashlib.sha256(('swap/'+p).encode()).digest()[0]<128 for p in primary])[:,None,None]
    da=ca[:,:,1:]-ca[:,:,:1];db=cb[:,:,1:]-cb[:,:,:1]
    fake=response(ca[:,:,:1]+np.where(mix,db,da),cb[:,:,:1]+np.where(mix,da,db))
    values={'initial':c,'symmetric':base,'shuffled':np.concatenate([base,fake],-1),
            'paired_response':np.concatenate([base,raw],-1)}
    y=z['metrics'].reshape(n,3,h,-1)[:,2,:,0]<.5
    meta={'parent':primary,'session':z['session'].reshape(n,3)[:,0],'part':z['part'].reshape(n,3)[:,0],
          'head':z['policy'],'eligible':eligible,'tests':tests}
    return values,y,meta


def get_models():
    for c in (.1,1.,10.):
        yield f'logistic-{c}',make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=500))
    for leaves in (7,15):
        yield f'hist-{leaves}',HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=leaves,
                    learning_rate=.06,min_samples_leaf=18,l2_regularization=2.,early_stopping=False,random_state=1202)


def ap(y,s,w=None):
    # Same tie convention as sklearn.average_precision_score.
    order=np.argsort(-s,kind='stable')
    end=np.r_[s[order][1:]!=s[order][:-1],True]
    y=y[order].astype(float)
    weight=np.ones(len(y)) if w is None else w[order]
    positives=np.cumsum(y*weight)[end];total=np.cumsum(weight)[end]
    if positives[-1]<=0:return np.nan
    return float(np.sum(np.diff(np.r_[0.,positives])*positives/np.maximum(total,1.e-12))/positives[-1])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'cache/simscale-feedback/full/measurements.npz')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    with np.load(args.data) as z:
        values,y,m=features(z)
    parts=m['part'];eligible=m['eligible'];heads=m['head']
    base_heads=(heads!=RESERVED)&(heads!='constant-velocity')
    report={'scope':'TRAIN-backed rendered perturbations; the outcome is third-sibling full-plan DAC failure',
            'head_names':heads.tolist(),'source':str(args.data),'fit_heads':heads[base_heads].tolist(),
            'filter_counts':{},'coverage':{}}
    for role in ('fit','val','hold'):
        part=parts==role
        mask=part&eligible
        report['filter_counts'][role]={name:int(np.sum(part&keep)) for name,keep in m['tests'].items()}
        report['coverage'][role]={'parents':int(mask.sum()),'recordings':len(set(m['session'][mask])),
              'all_parents':int(part.sum()),'parents_with_primary_event':int((y[mask][:,base_heads].any(1)).sum()),
              'positive_primary_policy_rows':int(y[mask][:,base_heads].sum())}
    args.out.mkdir(parents=True,exist_ok=True)
    held=report['coverage']['hold']
    if (held['parents']<60 or held['parents_with_primary_event']<15
            or any(report['coverage'][s]['parents_with_primary_event']<5 for s in ('fit','val'))):
        report.update(status='PASS',rule_met=False,reason='pre-registered coverage or event threshold was not reached')
        atomic_json(args.out/'summary.json',report);print(report['coverage'],flush=True);return
    n,h=y.shape
    mask2=lambda role,hsel:((parts==role)&eligible)[:,None]&hsel[None,:]
    fit=mask2('fit',base_heads);val=mask2('val',base_heads)
    predictions={};validation={}
    for name,x in values.items():
        quality=[]
        for kind,model in get_models():
            model.fit(x[fit],y[fit])
            sel=model.predict_proba(x[val])[:,1]
            quality.append((float(average_precision_score(y[val],sel)),kind,model))
        best=max(quality,key=lambda a:(a[0],a[1]))
        validation[name]={'selected':best[1],'AP':best[0],'all':[{'name':k,'AP':v} for v,k,_ in quality]}
        predictions[name]=best[2].predict_proba(x.reshape(n*h,-1))[:,1].reshape(n,h)
    ctrl=max(['initial','symmetric','shuffled'],key=lambda k:(validation[k]['AP'],k))
    report['validation']=validation;report['fixed_comparator']=ctrl
    blocks={}
    for population,hsel in [('primary',base_heads),('reserved_dictionary',heads==RESERVED),('constant_velocity',heads=='constant-velocity')]:
        use=mask2('hold',hsel);label=y[use]
        if not label.any() or label.all():
            blocks[population]={'positive':int(label.sum()),'n':len(label),'AP_gain':None,'why':'only one outcome class'}
            continue
        recs=np.broadcast_to(m['session'][:,None],(n,h))[use]
        u,ix=np.unique(recs,return_inverse=True)
        score_a=predictions['paired_response'][use];score_b=predictions[ctrl][use]
        rng=np.random.default_rng(20261202)
        diff=[]
        for _ in range(2000):
            effects=np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))[ix]
            item=ap(label,score_a,effects)-ap(label,score_b,effects)
            if np.isfinite(item):diff.append(item)
        blocks[population]={'n':len(label),'positive':int(label.sum()),'recordings':len(u),
               'AP_gain':ap(label,score_a)-ap(label,score_b),'ci95_AP_gain':np.quantile(diff,[.025,.975]).tolist(),
               'AP':{k:ap(label,s[use]) for k,s in predictions.items()},
               'AUROC':{k:float(roc_auc_score(label,s[use])) for k,s in predictions.items()}}
    report['holdout']=blocks
    main=blocks['primary'];reserved=blocks['reserved_dictionary']
    report['rule_met']=bool(main['AP_gain'] is not None and main['AP_gain']>=.03 and main['ci95_AP_gain'][0]>0
                            and reserved['AP_gain'] is not None and reserved['AP_gain']>0)
    report['status']='PASS'
    np.savez_compressed(args.out/'diagnostic-predictions.npz',parent=m['parent'],eligible=eligible,session=m['session'],
                   part=parts,head=heads,target=y,**predictions)
    atomic_json(args.out/'summary.json',report)
    print(report['rule_met'],blocks['primary'],flush=True)


if __name__=='__main__':main()
