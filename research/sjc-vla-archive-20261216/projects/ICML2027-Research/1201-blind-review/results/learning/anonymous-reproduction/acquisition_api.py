"""Online single-bit sessions for full-table labeling. Requires NumPy only."""
from copy import copy
import numpy as np

from acquisition import Model, local_optimal


def empirical_prior(base, tables, empirical_mass):
    tables=np.asarray(tables,int)
    if tables.ndim!=3 or tables.shape[1:]!=(base.worlds,base.actions):
        raise ValueError("historical menus must have identical named indices")
    tables,counts=np.unique(tables,axis=0,return_counts=True)
    extra, sources, priors, signatures=[],[],[],[]
    for table,n in zip(tables,counts):
        words=table.T@(1<<np.arange(base.worlds))
        allowed=(base.local[:,np.arange(base.actions),words]>0).all(axis=1)
        if not allowed.any():
            continue
        support=np.eye(1<<base.worlds)[words]
        extra.append(support)
        src=np.flatnonzero(allowed)[0]
        sources.append(base.representatives[src])
        signatures.append(base.signature[src])
        priors.append(n)
    if not extra:
        return base,0
    result=copy(base)
    result.local=np.concatenate([base.local,extra],axis=0)
    result.weights=np.concatenate([(1-empirical_mass)*base.weights,empirical_mass*np.asarray(priors)/sum(priors)])
    result.representatives=np.concatenate([base.representatives,sources])
    result.signature=np.concatenate([base.signature,signatures],axis=0)
    return result,int(sum(priors))


def build_model(states,*,eligible=None,weights=None,p_background=.5,background_groups=None,
                historical_tables=None,empirical_mass=.9):
    """Build once from public foreground states and optional development-only prior tables.

    historical_tables must contain complete 0/1 labels in a strictly aligned
    world/action menu and exclude the test reconstruction/family. They affect
    probability only. Deduplication of controls belongs to the caller.
    """
    if not 0<=empirical_mass<1:
        raise ValueError("empirical_mass must preserve positive mass on the base geometry support")
    x=np.asarray(states)
    m=Model(x,eligible,weights,p_background,background_groups)
    base_signatures=len(m.weights)
    nhist=0
    if historical_tables is not None and len(historical_tables) and empirical_mass:
        tables=np.asarray(historical_tables)
        if not np.isin(tables,[0,1]).all():
            raise ValueError("historical tables must have only 0 and 1")
        m,nhist=empirical_prior(m,tables,empirical_mass)
    m.metadata={"worlds":m.worlds,"actions":m.actions,"input_geometries":x.shape[-1],
                "distinct_foreground_signatures":base_signatures,"planning_mixture_components":len(m.weights),
                "admitted_historical_tables":nhist,"geometry_truncation":False}
    return m


class QuerySession:
    """One session per scene and policy. Empty-model fallback is never an audit."""
    def __init__(self, states=None, *, policy, model=None, eligible=None, weights=None,
                 p_background=.5, background_groups=None, historical_tables=None, empirical_mass=.9):
        if (states is None)==(model is None):
            raise ValueError("supply either public states or a prepared model")
        self.model=(model if model is not None else build_model(states,eligible=eligible,weights=weights,
                    p_background=p_background,background_groups=background_groups,
                    historical_tables=historical_tables,empirical_mass=empirical_mass))
        if policy not in ("local_optimal","local_fixed","fixed","gbs","ec2","lookahead","exhaustive"):
            raise ValueError("unrecognized policy")
        self.policy=policy
        self.state=self.model.start()
        self.local=self.state.marginal.copy()
        self.local_support=self.state.domains.copy()
        self.pending=None
        self.seen=np.zeros((self.model.worlds,self.model.actions),bool)
        self.direct=np.full(self.seen.shape,-1,dtype=np.int8)
        self.events=[]
        self.refused=False
        self.count_queries=0

    def labels(self):
        """Return [world,action] with -1 unknown/refused, 0 pass, 1 failure."""
        values=self.direct.copy()
        if self.refused or self.policy=="exhaustive":
            return values
        if self.policy.startswith("local_"):
            allow0=self.local_support.astype(int)@(1-self.model.bits)>0
            allow1=self.local_support.astype(int)@self.model.bits>0
            forced=~(allow0&allow1)
            values.T[forced]=allow1[forced]
        else:
            forced=~self.state.unknown
            values.T[forced]=self.state.can1[forced]
        return values

    def stop(self):
        """True when every cell is either resolved or directly queried and refused."""
        return bool(self.pending is None and not ((self.labels()<0)&~self.seen).any())

    def next_query(self):
        """Return (world_index,action_index) or None. Idempotent until observe."""
        if self.pending is not None:
            return self.pending
        unknown=(self.labels()<0)&~self.seen
        if not unknown.any():
            return None
        if self.refused or self.policy in ("exhaustive","local_fixed"):
            a,w=np.argwhere(unknown.T)[0]
            self.pending=(int(w),int(a))
        elif self.policy=="local_optimal":
            a=int(np.flatnonzero(unknown.any(axis=0))[0])
            # Give every logically possible word a positive planning weight even
            # if an externally specified extreme prior underflowed in aggregation.
            prior=np.where(self.local_support[a],np.maximum(self.local[a],np.finfo(float).tiny),0.)
            _,w=local_optimal(prior,self.model.bits)
            if w is None or not unknown[w,a]:
                raise AssertionError("invalid local decision-tree query")
            self.pending=(int(w),a)
        else:
            self.pending=self.state.select(self.policy)
        return self.pending

    def observe(self,world,action,bit):
        if self.pending!=(world,action) or self.seen[world,action]:
            raise ValueError("observation must match the single outstanding fresh query")
        if bit is not None and not isinstance(bit,(bool,np.bool_)) and not (isinstance(bit,(int,np.integer)) and bit in (0,1)):
            raise ValueError("expected a Boolean bit, 0, 1, or explicit refusal None")
        self.pending=None
        self.seen[world,action]=True
        self.count_queries+=1
        self.events.append((world,action,None if bit is None else int(bit)))
        if bit is None:
            self.refused=True
            return
        self.direct[world,action]=bit
        if self.refused or self.policy=="exhaustive":
            return
        if self.policy.startswith("local_"):
            allowed=self.model.bits[:,world]==int(bit)
            self.local_support[action]&=allowed
            self.local[action]*=allowed
            mass=self.local[action].sum()
            if mass<=0:
                self.local[action]=self.local_support[action].astype(float)
                mass=self.local[action].sum()
            self.local[action]/=mass
        else:
            self.state=self.state.observe(world,action,bool(bit))[0]
            if self.state is None:
                raise AssertionError("a query marked ambiguous must have both possible answers")

    def witness_pair(self,world,action):
        """For joint policies only. Outer-envelope alternatives can be abstract."""
        if self.refused or self.policy=="exhaustive" or self.policy.startswith("local_"):
            raise ValueError("joint witnesses require an active joint-domain policy")
        if not self.state.unknown[action,world]:
            return None
        return [self.state.witness(world,action,b) for b in (False,True)]
