"""Exact argmax of a known unary score plus a binary compatibility penalty, with lazy physical queries."""
import numpy as np


def possible(q,beta):
    q=np.asarray(q,dtype=np.float64)
    if q.ndim!=1 or not len(q) or not np.isfinite(q).all() or beta<0 or not np.isfinite(beta):
        raise ValueError('Expected a finite unary vector and a nonnegative finite strength')
    order=np.argsort(-q,kind='stable');leader=order[0];lower=q[leader]+beta*np.log(.01)
    competitive=(q[order]>lower)|((q[order]==lower)&(order<leader))
    return int(leader),order[competitive]


def select(q,beta,lookup,group=4):
    if group<1:raise ValueError('A physical evaluation must contain at least one candidate')
    winner,order=possible(q,beta)
    if len(order)<=1:return winner,0
    count=0
    for j in range(0,len(order),group):
        slots=order[j:j+group];bits=np.asarray(lookup(slots),dtype=bool)
        if bits.shape!=slots.shape:raise ValueError('Unexpected compatibility vector')
        count+=len(slots)
        good=np.flatnonzero(bits)
        if len(good):return int(slots[good[0]]),count
    return winner,count


def selfcheck():
    rng=np.random.default_rng(20261202);count=0
    for n in (1,3,7,64):
        for b in (0.,.005,.01,.04):
            penalty=b*np.log(.01)
            for i in range(64):
                q=rng.random(n) if i%2 else rng.integers(-3,2,n)*abs(penalty)
                bits=rng.random(n)<(.02 if i%3==0 else .5)
                for ec in (bits,np.zeros(n,bool),np.ones(n,bool)):
                    expected=int((q+np.where(ec,0.,penalty)).argmax())
                    for group in (1,4,7):
                        got,used=select(q,b,lambda s:ec[s],group)
                        if got!=expected or used>n:raise AssertionError((n,b,q,ec,expected,got))
                        count+=1
    return count


if __name__=='__main__':print(selfcheck(),flush=True)
