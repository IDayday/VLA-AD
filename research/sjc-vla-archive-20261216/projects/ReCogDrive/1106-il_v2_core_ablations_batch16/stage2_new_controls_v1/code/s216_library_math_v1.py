"""Main D-space/spherical directions, extended only by declared ancestry weights."""
import numpy as np

def fit_space(f,s,weights,geo):
    rms=np.sqrt(np.square(s-f).mean(1))
    if np.array_equal(weights,np.ones(len(weights))):
        proof=geo.fit_space(f,s,rms,'D','valid_shared384',48)
        return proof['basis'],dict(unit_weights_replay=True,normalization_floor=proof['normalization_floor'])
    order=np.argsort(rms,kind='stable');middle=rms[order][np.searchsorted(np.cumsum(weights[order]),weights.sum()/2)]
    floor=max(1e-12,1e-3*float(middle))
    x=(s-f)/np.maximum(rms,floor)[:,None]*np.sqrt(weights[:,None])
    _,singular,vt=np.linalg.svd(x,full_matrices=False)
    effective=int((singular>singular[0]*1e-10).sum());assert effective>=48
    basis=geo.old_geometry.signs(vt[:48].T)
    return basis,dict(unit_weights_replay=False,normalization_floor=floor,effective_rank=effective,
        source_weighted_median_for_floor=float(middle),uncentered=True,
        normalized_by_actual_pair_RMS=True,weighted_SVD='row times sqrt(ancestry weight)',
        spectrum=singular.tolist())

def cluster(g,weights,tokens,sessions,identity,geo):
    K=32
    if np.array_equal(weights,np.ones(len(weights))):
        geo.K_MENU=tuple(range(1,33))
        result=geo.cluster(g,'C_to_P',K,tokens,sessions,identity)
        return result['labels'],result['centers'],dict(unit_weights_replay=True,objective=float(result['objective']))
    u=g['orders']['C_to_P']['unit_directions'];nodir=g['orders']['C_to_P']['no_direction']
    assert not nodir.any(),'Positive high-quality pairs must have a non-degenerate repair; inspect rather than invent a direction'
    trials=[];priority=geo.priority(tokens,geo.seeded('weighted-empty-tie',identity))
    tie=np.empty(len(u),int);tie[priority]=np.arange(len(u))
    for restart in range(20):
        seed=geo.seeded('CLUSTER',identity,'valid_shared384',K,restart)
        rng=np.random.default_rng(seed);order=geo.priority(tokens,seed);chosen=[int(order[0])]
        while len(chosen)<K:
            cost=np.maximum(1-(u@u[chosen].T).max(1),0)*weights;cost[chosen]=0
            j=int(rng.choice(len(u),p=cost/cost.sum())) if cost.sum()>0 else next(int(i) for i in order if i not in chosen)
            assert j not in chosen;chosen.append(j)
        centers=u[chosen].copy();prior=None;trace=[]
        for iteration in range(300):
            distance=np.maximum(1-u@centers.T,0);labels=distance.argmin(1)
            nearest=distance[np.arange(len(u)),labels]
            farthest=sorted(range(len(u)),key=lambda i:(-weights[i]*nearest[i],int(tie[i]),i));used=set();resets=0
            for k in range(K):
                rows=np.flatnonzero(labels==k)
                mean=np.average(u[rows],axis=0,weights=weights[rows]) if len(rows) else np.zeros(384)
                norm=float(np.linalg.norm(mean))
                if norm<=1e-8:
                    j=next(i for i in farthest if i not in used);used.add(j);centers[k]=u[j];resets+=1
                else:centers[k]=mean/norm
            distance=np.maximum(1-u@centers.T,0);labels=distance.argmin(1)
            objective=float((distance[np.arange(len(u)),labels]*weights).sum())
            stop,relative,roundoff=geo.old_directions.convergence(prior,objective,len(u),resets)
            trace.append(dict(iteration=iteration,weighted_objective=objective,resets=resets))
            prior=objective
            if stop:break
        assert all(np.any(labels==k) for k in range(K)), 'Do not silently reduce K for empty groups'
        trials.append(dict(objective=objective,labels=labels.copy(),centers=centers.copy(),trace=trace,restart=restart))
    best=min(trials,key=lambda r:(r['objective'],r['restart']))
    return best['labels'],best['centers'],dict(unit_weights_replay=False,restarts=20,selected_restart=best['restart'],
        objective=best['objective'],trace=best['trace'],weighted_D_squared_initialization=True,
        first_initial_token_hash_rule_unchanged=True,weighted_unit_direction_means=True,
        unchanged_signed_cosine_metric=True,full384_cluster_before_projection=True)

def experts(f,s,weights,basis,labels,canonical,D0):
    q=(s-f)@basis;values=[np.zeros(384)];groups=[]
    for k in canonical:
        ix=np.flatnonzero(labels==k);unit=q[ix]/np.maximum(np.linalg.norm(q[ix],axis=1,keepdims=True),1e-12)
        mean=np.average(unit,axis=0,weights=weights[ix]);coefficient=mean/max(float(np.linalg.norm(mean)),1e-12)*D0*np.sqrt(384.)
        physical=(2*coefficient)@basis.T;physical*=min(1.,2*D0/max(float(np.sqrt(np.square(physical).mean())),1e-20))
        values.append(physical);groups.append(dict(cluster=int(k),members=ix.tolist(),pairs=len(ix),source_weight=float(weights[ix].sum())))
    result=np.asarray(values,dtype=np.float32)
    assert result.shape==(33,384) and not result[0].any() and np.isfinite(result).all()
    assert np.sqrt(np.square(result[1:].astype(float)).mean(1)).max()<=2*D0+1e-7
    return result,groups
