"""Exact logical closure and query policies for Y[world,action] = F OR B[action].

Foreground input is ternary [world,action,geometry]. Zero denotes an outer
envelope boundary and permits either outcome independently at that coordinate.
Every geometry with positive prior is included when issuing a hard label.
"""
from functools import lru_cache
import numpy as np


def _words(worlds):
    ids = np.arange(1 << worlds)
    return (ids[:, None] >> np.arange(worlds)) & 1


class Model:
    def __init__(self, states, eligible=None, weights=None, p_background=0.5, background_groups=None):
        states = np.asarray(states)
        if states.ndim != 3 or not np.isin(states, [-1, 0, 1]).all():
            raise ValueError("states must be [world,action,geometry] with entries -1,0,1")
        self.worlds, self.actions, geometries = states.shape
        if not 1 <= self.worlds <= 8 or min(self.actions, geometries) < 1:
            raise ValueError("need 1..8 worlds and positive action and geometry counts")
        if not 0 < p_background < 1:
            raise ValueError("background prior must preserve both possible bits")
        eligibility = np.ones(self.actions, bool) if eligible is None else np.asarray(eligible, bool)
        if eligibility.shape != (self.actions,):
            raise ValueError("one eligibility flag per action")
        raw = states.transpose(2, 1, 0).copy()
        raw[:, ~eligibility] = 0
        signatures, representatives, inv = np.unique(raw.reshape(geometries, -1), axis=0,
                                                    return_index=True, return_inverse=True)
        weights = np.ones(geometries) if weights is None else np.asarray(weights, float)
        if weights.shape != (geometries,) or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("one finite positive planning weight per geometry")
        self.representatives = representatives
        scaled=np.maximum(weights/weights.max(),np.finfo(float).tiny)
        aggregated=np.bincount(inv,weights=scaled)
        self.weights=aggregated/aggregated.sum()
        self.bits = _words(self.worlds)
        signature = signatures.reshape(-1, self.actions, self.worlds)
        possible = ((signature[:, :, None, :] == 0) |
                    (signature[:, :, None, :] == 2 * self.bits[None, None, :, :] - 1)).all(axis=-1)
        support=possible.copy()
        support[:,:,-1]=True
        self.local = (1 - p_background) * possible / possible.sum(axis=2, keepdims=True)
        self.local[:, :, -1] += p_background
        self.local[:, ~eligibility] = 1 / len(self.bits)
        self.signature=signature
        self.groups=np.zeros((self.actions,self.worlds),int)
        if background_groups is not None:
            groups = np.asarray(background_groups)
            if groups.shape != (self.actions, self.worlds):
                raise ValueError("expected one background group ID per action and world")
            self.groups=groups.copy()
            for a in np.flatnonzero(eligibility):
                support[:,a]=True
                self.local[:,a] = 1.
                for group in np.unique(groups[a]):
                    use = groups[a] == group
                    observation = self.bits[:, use]
                    foreground = signature[:, a, use]
                    allowed = ((foreground[:,None,:] == 0) | (foreground[:,None,:] == 2*observation-1)).all(axis=2)
                    support[:,a]&=allowed | observation.all(axis=1)[None,:]
                    visible = allowed * 2.**-(foreground == 0).sum(axis=1)[:,None]
                    self.local[:,a] *= ((1-p_background)*visible +
                                        p_background*observation.all(axis=1)[None,:])
            if not np.allclose(self.local.sum(axis=-1), 1):
                raise ValueError("background-group distribution failed normalization")
        support[:,~eligibility]=True
        self.local=np.where(support,np.maximum(self.local,np.finfo(float).tiny),0.)
        self.local/=self.local.sum(axis=-1,keepdims=True)
        self.eligible = eligibility

    def start(self):
        return State(self, self.weights, self.local)


class State:
    def __init__(self, model, weights, local, log_weights=None):
        self.model, self.weights, self.local = model, weights, local
        if log_weights is None:
            with np.errstate(divide="ignore"):
                log_weights=np.log(weights)
        self.log_weights=log_weights
        self.alive=np.isfinite(log_weights)
        self.marginal = np.einsum("h,hap->ap", weights, local)
        self.domains = local[self.alive].any(axis=0)
        self.can0 = self.domains.astype(int) @ (1 - model.bits) > 0
        self.can1 = self.domains.astype(int) @ model.bits > 0
        self.unknown = self.can0 & self.can1

    def observe(self, world, action, bit):
        if not isinstance(bit, (bool, np.bool_)):
            raise ValueError("bit oracle must return a Boolean")
        mask = self.model.bits[:, world] == bit
        local = self.local[:, action] * mask
        likelihood = local.sum(axis=1)
        with np.errstate(divide="ignore"):
            logjoint=self.log_weights+np.log(likelihood)
        if not np.isfinite(logjoint).any():
            return None, 0.
        log_probability=np.logaddexp.reduce(logjoint)
        normalized=logjoint-log_probability
        posterior = self.local.copy()
        posterior[:, action] = local / np.where(likelihood > 0, likelihood, 1)[:, None]
        return State(self.model, np.exp(normalized), posterior, normalized), float(np.exp(log_probability))

    def witness(self, world, action, bit):
        eligible_words = (self.model.bits[:, world] == bit) & (self.local[:, action] > 0)
        geometries = np.flatnonzero(eligible_words.any(axis=1) & self.alive)
        if not len(geometries):
            return None
        h = geometries[0]
        words = self.local[h].argmax(axis=1)
        words[action] = np.flatnonzero(eligible_words[h])[0]
        background=[];foreground=[]
        for a,word in enumerate(words):
            if not self.model.eligible[a]:
                background.append(None);foreground.append(None)
                continue
            observed=self.model.bits[word]
            signature=self.model.signature[h,a]
            fg=observed.copy()
            b=np.zeros(self.model.worlds,int)
            for group in np.unique(self.model.groups[a]):
                use=self.model.groups[a]==group
                if observed[use].all() and (signature[use]==-1).any():
                    b[use]=1
                    fg[use]=signature[use]==1
            if not np.array_equal(fg|b,observed):
                raise AssertionError("invalid modeled witness")
            background.append(b.tolist());foreground.append(fg.tolist())
        return {"geometry_index": int(self.model.representatives[h]), "action_words": words.tolist(),
                "background_by_action_world":background,"foreground_by_action_world":foreground}

    def select(self, policy):
        choices = [(int(w), int(a)) for a, w in np.argwhere(self.unknown)]
        if not choices:
            return None
        if policy == "fixed":
            return choices[0]
        probabilities = self.marginal @ self.model.bits
        if policy == "gbs":
            return max(choices, key=lambda q: _tie(probabilities[q[1], q[0]] * (1-probabilities[q[1], q[0]])))
        if policy == "ec2":
            return self._edge_choice(choices)
        if policy == "lookahead":
            return self._lookahead(choices)
        raise ValueError(f"unknown policy {policy!r}")

    def _lookahead(self, choices):
        # Batch all hypothetical one-bit posterior marginals. Conditional on
        # theta, other actions remain independent of the queried action.
        actions=np.asarray([a for _,a in choices])
        worlds=np.asarray([w for w,_ in choices])
        bit_mask=self.model.bits[:,worlds].T
        yes=np.einsum("hkp,kp->kh",self.local[:,actions,:],bit_mask)
        rows=np.arange(len(choices))
        residual=np.zeros(len(choices))
        for outcome in (False,True):
            joint=(yes if outcome else 1-yes)*self.weights
            # Recompute the complementary likelihood directly. It preserves
            # exact zeros and ones when finite-word summation is inexact.
            if not outcome:
                joint=np.einsum("hkp,kp->kh",self.local[:,actions,:],1-bit_mask)*self.weights
            probability=joint.sum(axis=1)
            other=joint @ self.local.reshape(len(self.weights),-1)
            other=other.reshape(len(choices),self.model.actions,-1)
            other[rows,actions]=self.marginal[actions]*(bit_mask if outcome else 1-bit_mask)
            norm=other/np.where(probability>0,probability,1)[:,None,None]
            flat=norm.reshape(-1,len(self.model.bits))
            block=max(1, 250000//(3**self.model.worlds))
            bills=np.concatenate([local_bills(flat[i:i+block],self.model.bits)
                                  for i in range(0,len(flat),block)])
            residual+=probability*bills.reshape(len(choices),-1).sum(axis=1)
        return choices[min(range(len(choices)),key=lambda i:_tie(residual[i]))]

    def _edge_choice(self, choices):
        # K(h,k) is the conditional probability that two independent complete
        # tables drawn under h and k are equal.  Replacing one action's factor
        # gives sum of squared table masses in each outcome without 2**A rows.
        active = self.weights > 0
        weights, local = self.weights[active], self.local[active]
        probs = self.marginal @ self.model.bits
        # Bound temporary kernel memory without dropping a single geometry.
        # The 32 MiB target covers all A kernels in this stripe plus work arrays.
        width=max(1,min(len(weights),(32*1024**2)//(8*len(weights)*(self.model.actions+5))))
        squared_yes=np.zeros(len(choices)); total_squared=0.
        for start in range(0,len(weights),width):
            block=slice(start,start+width)
            kernels=[v[block] @ v.T for v in local.transpose(1,0,2)]
            joint=np.outer(weights[block],weights)
            for kernel in kernels:
                joint*=kernel
            total_squared+=joint.sum()
            for i,(w,a) in enumerate(choices):
                other=np.divide(joint,kernels[a],where=kernels[a]>0,out=np.zeros_like(joint))
                yes=local[:,a,self.model.bits[:,w]==1]
                squared_yes[i]+=(other*(yes[block]@yes.T)).sum()
        def residual(i):
            w,a=choices[i]; p=probs[a,w]
            return _tie(p*(p**2-squared_yes[i])+(1-p)*((1-p)**2-(total_squared-squared_yes[i])))
        return choices[min(range(len(choices)),key=residual)]


def _tie(value):
    return round(float(value), 12)


def local_bills(marginals, bits):
    """Bayes-optimal expected number of bit tests for each isolated action."""
    if bits.shape[1] == 2:
        # order of word bits is 00,10,01,11 in world-0-first notation
        m = marginals
        def unresolved(i, j):
            return (m[:, i] + m[:, j]) * ((m[:, i] > 0) & (m[:, j] > 0))
        after0 = unresolved(0, 2) + unresolved(1, 3)
        after1 = unresolved(0, 1) + unresolved(2, 3)
        return ((m > 0).sum(axis=1) > 1) * (1 + np.minimum(after0, after1))
    return _batch_local(marginals, bits.shape[1])


def _batch_local(prior, worlds):
    # For a subset of unasked bits U, matrix rows index actions and columns are
    # assignments to the observed bits. Values store probability-weighted costs.
    cost, mass, size = {}, {}, {}
    mask = (1 << worlds)-1
    mass[0], size[0], cost[0] = prior, (prior > 0).astype(int), np.zeros_like(prior)
    for free in range(1,1 << worlds):
        best = None
        for w in range(worlds):
            test = 1 << w
            if not free & test:
                continue
            child = free ^ test
            low, high = _local_children(worlds, free, test)
            if best is None:
                mass[free] = mass[child][:,low] + mass[child][:,high]
                size[free] = size[child][:,low] + size[child][:,high]
            residual = cost[child][:,low] + cost[child][:,high]
            best = residual if best is None else np.minimum(best, residual)
        cost[free] = np.where(size[free] > 1, mass[free] + best, 0.)
    return cost[mask][:,0]


@lru_cache(maxsize=None)
def _local_children(worlds, free, test):
    order = np.arange(1<<worlds)
    words = order[(order & free) == 0]
    children = order[(order & (free ^ test)) == 0]
    return np.searchsorted(children,words), np.searchsorted(children,words | test)


def local_optimal(p, bits):
    @lru_cache(maxsize=None)
    def solve(support):
        if len(support) <= 1:
            return 0., None
        denom = p[list(support)].sum()
        best = (np.inf, None)
        for w in range(bits.shape[1]):
            zero = tuple(i for i in support if not bits[i, w])
            one = tuple(i for i in support if bits[i, w])
            if zero and one:
                cost = 1 + sum(p[list(s)].sum() / denom * solve(s)[0] for s in (zero, one))
                if _tie(cost) < best[0]:
                    best = (_tie(cost), w)
        return best
    return solve(tuple(np.flatnonzero(p > 0)))


def replay(model, query, policy="lookahead", budget=None, include_witnesses=False):
    """A callable oracle can return a bit or None. Contradictions trigger direct query fallback."""
    state, events, anomaly = model.start(), [], None
    labels = np.full((model.worlds, model.actions), -1, dtype=np.int8)
    while len(events) < (model.worlds * model.actions if budget is None else budget):
        if state is None:
            remaining = np.argwhere(labels.T < 0)
            if not len(remaining):
                break
            a, w = map(int, remaining[0])
        else:
            choice = state.select(policy)
            if choice is None:
                break
            w, a = choice
        bit = query(w, a)
        if bit is not None and not isinstance(bit, (bool, np.bool_)):
            raise ValueError("one Boolean or refusal required")
        labels[w, a] = 2 if bit is None else int(bit)
        if state is not None:
            state = None if bit is None else state.observe(w, a, bit)[0]
            if state is None:
                anomaly = {"after": len(events)+1, "type": "refusal" if bit is None else "outside_support"}
        events.append([w, a, None if bit is None else int(bit)])
    pairs = {}
    if state is not None:
        labels.T[~state.unknown] = state.can1[~state.unknown]
        if include_witnesses:
            for a,w in np.argwhere(state.unknown):
                pairs[f"{w},{a}"] = [state.witness(w, a, b) for b in (False, True)]
    labels[labels == 2] = -1
    return {"events": events, "labels": labels.tolist(), "witnesses": pairs, "anomaly": anomaly}


def independent_policy(model, query):
    """Each action uses its marginal prior and Bayes-optimal isolated decision tree."""
    events, labels = [], np.empty((model.worlds, model.actions), int)
    for a in range(model.actions):
        p = model.start().marginal[a].copy()
        while True:
            _, w = local_optimal(p, model.bits)
            if w is None:
                labels[:, a] = model.bits[p.argmax()]
                break
            bit = query(w, a)
            if not isinstance(bit, (bool, np.bool_)):
                raise ValueError("independent development replay expects a bit")
            events.append([w, a, int(bit)])
            p *= model.bits[:, w] == bit
            if p.sum() == 0:
                raise ValueError("truth outside local support")
            p /= p.sum()
    return {"events": events, "labels": labels.tolist()}
