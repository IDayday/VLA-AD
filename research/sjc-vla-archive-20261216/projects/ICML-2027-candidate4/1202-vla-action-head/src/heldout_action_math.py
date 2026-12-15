"""Fixed-coordinate action-loss prediction from E only, plus a set-dominance diagnostic."""
import math
import numpy as np

METHODS=('minimax','all_edge_softplus','hard16','structured','single_010','single_005',
         'rank_levels','return_levels','winner','soft_return','nearest_E_score','uniform_D')
TAU=.25
GAP=.15
TIE=1e-7
SAT=1e-10
HIGH=.05
BITS=(32*31//2+7)//8


def decision_distances(e,d):
    return .5*np.square(d[:,None]-e).sum(-1)


def preference_geometry(e,utility,dist):
    i,j=np.triu_indices(len(e),1)
    gap=utility[i]-utility[j]
    material=np.abs(gap)>=GAP
    denom=np.linalg.norm(e[i]-e[j],axis=1)
    keep=material&(denom>1e-9)
    a,b=i[keep],j[keep]; norm=denom[keep]; raw_gap=gap[keep]
    if len(norm):
        diff=(dist[:,a]-dist[:,b])/norm
    else:
        diff=np.empty((len(dist),0))
    return a,b,norm,raw_gap,diff,int((material&~keep).sum())


def level_surrogates(e,dist,score):
    """Original objective formulas over E prototypes and arbitrary D queries; stable E-ID ties."""
    q=np.asarray(score,dtype=np.float32).astype(np.float64)
    best=q.max(); span=best-q.min()
    stable=np.argsort(q,kind='stable')
    sorted_q=q[stable]; jump=np.diff(sorted_q)
    near=dist.argmin(1)   # caller provides ascending E original IDs
    dd=dist[:,stable]
    # Choose prefix/suffix E row using the distance and then original E index.
    low=np.empty((len(dist),len(q)-1),dtype=int); high=np.empty_like(low)
    for k in range(len(q)-1):
        low_idx=np.sort(stable[:k+1]); high_idx=np.sort(stable[k+1:])
        low[:,k]=low_idx[dist[:,low_idx].argmin(1)]
        high[:,k]=high_idx[dist[:,high_idx].argmin(1)]
    dr=np.arange(len(dist))[:,None]
    r=np.linalg.norm(e[high]-e[low],axis=-1).clip(min=.05)
    errors=(dist[dr,high]-dist[dr,low])/r
    sp=np.logaddexp(0.,errors/TAU)/math.log(2.)
    def cutoff(band):
        chosen=(sorted_q[:-1]<best-band)&(sorted_q[1:]>=best-band)
        return span*(sp@chosen.astype(float))
    nonzero=jump>0
    rank=span*(sp@nonzero.astype(float))/max(1,np.count_nonzero(nonzero))
    levels=sp@jump
    winners=dist[:,q>=best-1e-6].min(1)
    structured=np.maximum(0.,(best-q+(winners[:,None]-dist)/TAU).max(1))
    logits=-dist/TAU; density=np.exp(logits-logits.max(1,keepdims=True)); density/=density.sum(1,keepdims=True)
    soft=best-density@q
    return structured,cutoff(.1),cutoff(.05),rank,levels,cutoff(1e-6),soft,-np.asarray(score)[near]


def predict(e,d,utility,prng):
    if (e.shape,d.shape,utility.shape)!=((32,32),(32,32),(32,)):
        raise ValueError('Each blind fold expects 32 E samples and 32 wholly unlabeled D actions')
    dist=decision_distances(e,d)
    i,j,r,gap,base_diff,degenerate=preference_geometry(e,utility,dist)
    sign=np.sign(gap); random_sign=prng.permutation(sign)
    margins=base_diff*sign; flipped_margins=base_diff*random_sign
    if len(r):
        minimax=np.maximum(0,margins.max(1)); absolute=np.abs(gap)
        smooth=(np.logaddexp(0.,margins/TAU)*absolute).mean(1)/math.log(2.)
        take=np.argsort(-absolute/(r.clip(min=.03)+.22),kind='stable')[:16]
        hard=(np.logaddexp(0.,(base_diff*sign*r/r.clip(min=.03))[:,take]/TAU)*absolute[take]).mean(1)/math.log(2.)
    else:
        minimax=smooth=hard=np.zeros(len(d))
    losses=np.stack((minimax,smooth,hard,*level_surrogates(e,dist,utility),np.zeros(len(d))))
    if losses.shape!=(len(METHODS),32) or not np.isfinite(losses).all() or (sign>0).sum()!=(random_sign>0).sum():
        raise ValueError('Invalid E-only decision objective or shuffled orientation null')
    seen=np.stack([np.packbits(q<=SAT,bitorder='little',axis=1) for q in (margins,flipped_margins)])
    bitpack=np.pad(seen,((0,0),(0,0),(0,BITS-seen.shape[-1])))
    return losses,bitpack,i,j,sign.astype(np.int8),random_sign.astype(np.int8),degenerate


def monotone(bits, high):
    """Exact bad-point upward closures of all highs and the most favorable single high."""
    lo=~high
    if not np.any(high):
        raise ValueError('Every decision deck has at least one highest true return')
    h,b=bits[high],bits[lo]
    dominate=np.all((h[:,None]&~b[None])==0,axis=-1)
    forced_any=dominate.any(0)
    per_high=dominate.sum(1)
    coverage=np.zeros(len(high),dtype=np.bool_); coverage[lo]=forced_any
    return {'high_n':int(high.sum()),'bad_n':int(lo.sum()),'all_high_forced_bad_n':int(forced_any.sum()),
            'one_high_min_forced_bad_n':int(per_high.min()),'high_with_any_forced_bad_n':int((per_high>0).sum()),
            'unique_satisfaction_vectors_n':len(np.unique(bits,axis=0)),
            'bad_equal_satisfaction_to_high_n':int(np.sum((h[:,None]==b[None]).all(-1).any(0)))},coverage
