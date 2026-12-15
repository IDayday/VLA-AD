"""Known-size, unknown-gap HUG numerical study. NumPy and SciPy only."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

F = np.longdouble
LOW, HIGH = F(0), F(100)
EGO_HALF = (F('1.5'), F('0.8'))
EPS = F('0.001')


def read(path):
    return json.loads(path.read_bytes())


def write(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.partial')
    with temp.open('x', encoding='utf-8') as f:
        json.dump(result, f, allow_nan=False, separators=(',', ':'))
    temp.replace(path)


@dataclass(frozen=True)
class PublicCase:
    paths: np.ndarray
    displacement: np.ndarray
    length: float
    width: float
    eligible: np.ndarray

    @classmethod
    def from_record(cls, raw):
        # The extractor has access to the offline record. Its public return
        # value contains only allowed fields and never exposes the true gap.
        width, length = raw['foreground_boxes'][0][0][3:5]
        return cls(np.asarray(raw['candidate_paths'], dtype=F), np.asarray(raw['displacement'], dtype=F),
                   length, width, np.asarray(raw['route_safe_for_factorization'], bool))


def slabs(x, y, yaw, disp, length, width, pad):
    c, s = np.cos(yaw), np.sin(yaw)
    directions = ((F(1), F(0)), (F(0), F(1)), (c, s), (-s, c))
    lower, upper = LOW, HIGH
    for ux, uy in directions:
        radius = (EGO_HALF[0] * abs(ux*c + uy*s) + EGO_HALF[1]*abs(-ux*s+uy*c) +
                  F(length)*abs(ux)/2 + F(width)*abs(uy)/2 + pad)
        offset = ux * (disp - x) - uy * y
        if radius < 0 or (ux == 0 and abs(offset) > radius):
            return None
        if ux:
            first, last = (-radius-offset)/ux, (radius-offset)/ux
            lower, upper = max(lower, min(first, last)), min(upper, max(first, last))
            if lower > upper:
                return None
    return lower, upper


def merge(intervals):
    result = []
    for lo, hi in sorted(x for x in intervals if x is not None):
        if result and lo <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], hi))
        else:
            result.append((lo, hi))
    return result


def union_grid(case, pad=F(0)):
    if case.paths.ndim != 3 or case.paths.shape[1:] != (17, 3) or case.displacement.shape != (6, 17):
        raise ValueError('Expected 6 world programs and 17 aligned samples')
    if len(case.eligible) != len(case.paths) or min(case.width, case.length) <= 0:
        raise ValueError('Bad eligibility or known dimensions')
    if np.any(case.paths[:, 0] != 0) or np.any(case.displacement[:, 0] != 0):
        raise ValueError('Expected anchored paths and displacement')
    per_tick = [[[slabs(*p, d, case.length, case.width, pad) for p,d in zip(path[1:], world[1:])]
                 for path in case.paths] for world in case.displacement]
    return [[merge(union) for union in row] for row in per_tick], per_tick


def kind(intervals):
    if not intervals:
        return 'empty'
    if len(intervals) > 1:
        return 'disconnected'
    lo, hi = intervals[0]
    if lo == hi:
        return 'singleton_zero' if lo == LOW else 'singleton_positive'
    if lo > LOW:
        return 'positive_start'
    return 'whole' if hi == HIGH else 'prefix'


def threshold(intervals):
    if not intervals:
        return F(-1)
    return intervals[0][1] if len(intervals) == 1 and intervals[0][0] == LOW else None


def interval_data(grid):
    return [[[[float(l), float(r)] for l,r in union] for union in row] for row in grid]


def atomize(inner, outer):
    edges = sorted({LOW, HIGH} | {v for grid in (inner,outer) for row in grid for union in row for pair in union for v in pair})
    endpoints = [(v, v) for v in edges]
    patches = sorted(endpoints + list(zip(edges[:-1], edges[1:])))
    starts, stops = np.array(patches, dtype=F).T
    shape = (len(inner), len(inner[0]), len(patches))
    states = np.empty(shape, np.int8)
    for w,a in product(range(shape[0]), range(shape[1])):
        def cover(union):
            out = np.zeros(shape[-1],bool)
            for l,r in union:
                out |= (l <= starts) & (stops <= r)
            return out
        positive, maybe = cover(inner[w][a]),cover(outer[w][a])
        if np.any(positive & ~maybe):
            raise ValueError('The inner geometry escaped the outer geometry')
        states[w,a] = np.where(positive, 1, np.where(maybe, 0, -1))
    # Endpoint atoms get strictly positive planning mass but keep actual logical
    # support even though they have Lebesgue measure zero. No historical labels.
    weights = np.where(stops > starts, stops - starts, F('1e-12')).astype(float)
    return states, weights, patches


class Model:
    def __init__(self, states, weights, eligible):
        self.worlds,self.actions,_ = states.shape
        self.bits = (np.arange(1 << self.worlds)[:,None] >> np.arange(self.worlds)) & 1
        self.word_count = len(self.bits)
        self.eligible = eligible
        st = states.transpose(2,1,0).copy()
        st[:,~eligible] = 0
        row, poss = np.unique(st.reshape(len(st),-1), axis=0, return_inverse=True)
        self.signature = row.reshape(-1,self.actions,self.worlds)
        self.weights = np.bincount(poss,weights) / weights.sum()
        ability = ((self.signature[:,:,None,:] == 0) |
                   (self.signature[:,:,None,:] == 2*self.bits[None,None,:,:]-1)).all(axis=-1)
        self.local = .5 * ability / ability.sum(axis=2,keepdims=True)
        self.local[:,:,-1] += .5
        self.local[:,~eligible] = 1/self.word_count
        self.hamming = self.bits.sum(axis=1)

    def compatible(self, table):
        words = table.T @ (1 << np.arange(self.worlds))
        return bool((self.local[:,np.arange(self.actions),words]>0).all(axis=1).any())


class Session:
    def __init__(self, model, bit_oracle):
        self.model,self.oracle = model,bit_oracle
        self.local,self.weights = model.local.copy(),model.weights.copy()
        self.events = []

    def support(self):
        return self.local[self.weights>0].any(axis=0)

    def labels(self):
        allowed = self.support().astype(int)
        can1,can0 = allowed@self.model.bits>0,allowed@(1-self.model.bits)>0
        return np.where(can1 & can0, -1, can1.astype(int)).T

    def ask(self, w, a, stage):
        bit = self.oracle(w,a)
        col = self.local[:,a]*(self.model.bits[:,w] == bit)
        likelihood = col.sum(axis=1)
        self.weights *= likelihood
        if self.weights.sum() == 0:
            raise ValueError('No exact compatible gap/background after a native query')
        self.weights /= self.weights.sum()
        self.local[:,a] = col / np.where(likelihood == 0,1,likelihood)[:,None]
        self.events.append([int(w),int(a),int(bit),stage])
        return bit

    def gbs(self, stage='gbs'):
        while True:
            w,a = np.where(self.labels() == -1)
            if len(w) == 0:
                return self.labels()
            prob = (np.einsum('h,hap->ap', self.weights, self.local) @ self.model.bits).T
            i = max(range(len(w)),key=lambda j:(round(float(prob[w[j],a[j]]*(1-prob[w[j],a[j]])),13),-int(a[j]),-int(w[j])))
            self.ask(w[i],a[i],stage)


def local_bayes(model, oracle):
    prior = np.einsum('h,hap->ap',model.weights,model.local)
    labels = np.empty((model.worlds,model.actions),int)
    events = []
    for a, mass in enumerate(prior):
        @lru_cache(None)
        def best(words):
            if len(words) == 1:
                return 0.,None
            prob = sum(mass[u] for u in words)
            scores = []
            for w in range(model.worlds):
                lo = tuple(u for u in words if not (u>>w)&1)
                hi = tuple(u for u in words if (u>>w)&1)
                if lo and hi:
                    scores.append((1+sum(mass[u] for u in lo)*best(lo)[0]/prob+
                                   sum(mass[u] for u in hi)*best(hi)[0]/prob,w))
            return min(scores,key=lambda x:(round(x[0],13),x[1]))
        possible = tuple(np.flatnonzero(mass>0))
        while len(possible) > 1:
            _,w = best(possible)
            bit = oracle(w,a)
            events.append([int(w),a,int(bit),'local_bayes'])
            possible = tuple(u for u in possible if (u>>w)&1 == bit)
        if len(possible) != 1:
            raise ValueError('Native table lies outside local support')
        labels[:,a]=model.bits[possible[0]]
    return labels,events


def bisection(model, oracle, threshold_grid):
    session = Session(model,oracle)
    active = []
    for a in range(model.actions):
        col = [threshold_grid[w][a] for w in range(model.worlds)]
        if not model.eligible[a] or any(x is None for x in col):
            continue
        first = min(range(model.worlds),key=lambda w:(col[w],w))
        answer = session.labels()[first,a]
        if answer < 0:
            answer = session.ask(first,a,'easiest')
        if answer == 0:
            active.append(a)
    while True:
        labels = session.labels()
        pairs = {threshold_grid[w][a]:(w,a) for a in reversed(active) for w in reversed(range(model.worlds))
                 if labels[w,a] < 0}
        if not pairs:
            break
        keys = sorted(pairs)
        session.ask(*pairs[keys[(len(keys)-1)//2]],'shared_bisection')
    result = session.gbs('exact_gap_general_fallback')
    return result,session.events


def independent_bisection(model, oracle, threshold_grid):
    marginal=np.einsum('h,hap->ap',model.weights,model.local)
    labels=np.empty((model.worlds,model.actions),int)
    observations=[]
    for a in range(model.actions):
        single = copy(model)
        single.actions = 1
        single.weights = np.ones(1)
        single.local = marginal[None,a:a+1]
        single.eligible=model.eligible[a:a+1]
        col = [[row[a]] for row in threshold_grid]
        adapted=lambda w,i:oracle(w,a)
        if single.eligible[0] and all(row[0] is not None for row in col):
            # In one column the all-failure B=1 state is simply the
            # highest-risk rank. Direct rank search does not pay a separate
            # easiest-world screening query. At most W+1 distinct words.
            words = list(sorted(np.flatnonzero(marginal[a]>0),key=lambda q:(model.hamming[q],q)))
            if len(words)>model.worlds+1 or np.any(np.diff(model.bits[words],axis=0)<0):
                raise AssertionError('Nominal one-column support is not a nested chain')
            events=[]
            while len(words)>1:
                counts=model.bits[words].sum(axis=0)
                available=np.flatnonzero((counts>0)&(counts<len(words)))
                w=int(min(available,key=lambda wi:(max(counts[wi],len(words)-counts[wi]),wi)))
                bit=adapted(w,0)
                events.append([w,0,int(bit),'one_column_rank_bisection'])
                words=[q for q in words if model.bits[q,w]==bit]
            values=model.bits[words[0],:,None]
        else:
            values,events = local_bayes(single,adapted)
        labels[:,a]=values[:,0]
        observations.extend([w,a,bit,stage] for w,_,bit,stage in events)
    return labels,observations


def min_local_certificate(model, truth):
    cols = truth.T @ (1 << np.arange(model.worlds))
    possible = model.local.any(axis=0)
    total = 0
    for a, y in enumerate(cols):
        alternatives = [i^y for i in np.flatnonzero(possible[a]) if i != y]
        total += min(m.bit_count() for m in range(model.word_count) if all(d&m for d in alternatives))
    return total


def min_joint_certificate(model, truth, priority=None):
    w,a = model.worlds,model.actions
    words = truth.T @ (1 << np.arange(w))
    poss = model.local > 0
    possible = (poss[:,np.arange(a),words]).all(axis=1)
    if not possible.any():
        raise ValueError('No exact certificate for an unsupported label table')
    current = 0
    active = set()
    distances = words[:,None] ^ np.arange(model.word_count)
    score = model.hamming[distances]
    if priority is not None:
        win = min(range(a),key=lambda j:(int(truth[:,j].sum()),int(priority[j])))
    iters = 0
    while True:
        fixed = np.array([(current >> (j*w)) & (model.word_count-1) for j in range(a)])
        allowed = poss & ((distances & fixed[:,None]) == 0)
        rivals = set()
        for h in np.flatnonzero(allowed.any(axis=2).all(axis=1)):
            cost = np.where(allowed[h],score,w*a+1)
            word = cost.argmin(axis=1)
            if priority is None:
                if np.array_equal(word,words):
                    alt = np.where(distances != 0,cost,w*a+1)
                    i,j = np.unravel_index(alt.argmin(),alt.shape)
                    if alt[i,j]>w*a:
                        continue
                    word[i]=j
                rivals.add(sum(int(x)<<(i*w) for i,x in enumerate(word^words)))
            else:
                risk = model.hamming
                for other in range(a):
                    if other == win:
                        continue
                    delta = int(priority[other]>priority[win])
                    valid = allowed[h,other,:,None] & allowed[h,win,None,:] & (risk[:,None]+delta <= risk[None,:])
                    if not valid.any():
                        continue
                    scores = np.where(valid, cost[other,:,None]+cost[win,None,:], 2*(w*a+1)+1)
                    i,j = np.unravel_index(scores.argmin(),scores.shape)
                    alt=word.copy(); alt[other]=i; alt[win]=j
                    rivals.add(sum(int(x)<<(i*w) for i,x in enumerate(alt^words)))
        if not rivals:
            return dict(minimum=current.bit_count(),iterations=iters,cuts=len(active),
                        tests=[[k%w,k//w] for k in range(w*a) if (current>>k)&1])
        if 0 in rivals or any(r & current for r in rivals):
            raise AssertionError('Invalid competing table')
        active.update(rivals)
        constraints = [d for d in sorted(active) if not any(d!=e and (d&e)==e for e in active)]
        matrix=np.asarray([[int((r>>k)&1) for k in range(w*a)] for r in constraints])
        result=milp(np.ones(w*a),integrality=np.ones(w*a),bounds=Bounds(0,1),
                    constraints=LinearConstraint(csr_matrix(matrix),1,np.inf),options={'mip_rel_gap':0.})
        if not result.success or abs(round(result.fun)-result.mip_dual_bound)>1e-6:
            raise ArithmeticError('The MILP failed to certify its bound')
        current = sum(1<<k for k,x in enumerate(result.x) if x>.5)
        iters+=1


def direct_sat(path, displacement, length, width, gap):
    """Independent corner/polygon projection, without solving for gap."""
    collide, min_margin = [],[]
    corners0 = np.array([[-1,-1],[-1,1],[1,-1],[1,1]],dtype=F)
    frontbox = corners0 * [F(length)/2,F(width)/2]
    for (x,y,yaw),p in zip(path[1:],displacement[1:]):
        c,s=np.cos(yaw),np.sin(yaw)
        axes=np.array([[1,0],[0,1],[c,s],[-s,c]],dtype=F)
        shape_a = (corners0*np.array(EGO_HALF)) @ np.array([[c,s],[-s,c]]) + [x,y]
        shape_b = frontbox + [gap+p,F(0)]
        aa,bb = shape_a@axes.T,shape_b@axes.T
        margin = max(np.max(aa.min(axis=0)-bb.max(axis=0)),np.max(bb.min(axis=0)-aa.max(axis=0)))
        collide.append(margin<=0)
        min_margin.append(margin)
    return np.array(collide),np.array(min_margin)


def is_inside(intervals, g):
    return bool(any(l<=g<=r for l,r in intervals))


def independent_checks(case, union, per_tick, rng, samples):
    checks, boundary = 0,0
    for w,a in product(range(len(union)),range(len(union[0]))):
        points = set(map(F,rng.uniform(0,100,samples))) | {LOW,HIGH}
        for l,r in union[w][a]:
            points.update([l,r,(l+r)/2])
            for edge in (l,r):
                points.update([max(LOW,edge-F('0.00001')),min(HIGH,edge+F('0.00001'))])
        for gap in sorted(points):
            actual,margin=direct_sat(case.paths[a],case.displacement[w],case.length,case.width,gap)
            predicted=np.array([v is not None and v[0]<=gap<=v[1] for v in per_tick[w][a]])
            if np.any(actual!=predicted):
                if np.max(np.abs(margin[actual!=predicted]))>F('2e-12'):
                    raise AssertionError(('analytic versus independent SAT',w,a,float(gap),margin[actual!=predicted].tolist()))
                boundary+=int(np.count_nonzero(actual!=predicted))
            if predicted.any() != is_inside(union[w][a],gap):
                raise AssertionError('SAT intervals were merged incorrectly')
            checks+=len(actual)
    return dict(projected_time_tests=checks,boundary_roundoff_disagreements=boundary)


def read_case(data, entry):
    path = data / entry['path']
    if path.is_symlink() or not path.resolve().is_relative_to(data.resolve()):
        raise ValueError('The case path escapes the anonymous data bundle')
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != entry['sha256']:
        raise ValueError('Anonymous numerical input failed its checksum')
    packet = json.loads(raw)
    if packet['case'] != entry['case'] or packet['split'] != entry['split']:
        raise ValueError('Mismatched case identifier')
    return packet


def true_gap_audit(packet, case, unions, inner, outer, truth):
    anchor = packet['foreground_boxes'][0][0]
    gap = F(anchor[0])
    aligned = bool(LOW<=gap<=HIGH and abs(anchor[1])<=1e-7 and abs(anchor[6])<=1e-7)
    nominal = np.array([[is_inside(u,gap) for u in row] for row in unions])
    must = np.array([[is_inside(u,gap) for u in row] for row in inner])
    maybe = np.array([[is_inside(u,gap) for u in row] for row in outer])
    receipt = np.array(packet['full_geometry_receipt']['foreground'],bool)
    bad_nominal = np.argwhere(nominal!=receipt).tolist()
    bad_guard = np.argwhere((must&~receipt) | (receipt&~maybe)).tolist()
    bg = []
    for a in range(len(case.paths)):
        if not case.eligible[a]:
            bg.append(None)
        else:
            bg.append([b for b in (0,1) if np.array_equal(truth[:,a],nominal[:,a]|b)])
    return dict(real_gap=float(gap),model_alignment_within_1e7=aligned,
                nominal_foreground_native_mismatch=bad_nominal,guard_foreground_native_mismatch=bad_guard,
                possible_background_bits_at_true_gap=bg,
                all_eligible_columns_fit_true_gap=aligned and all(b is None or b for b in bg))


def query_methods(model, truth, thresh, priorities):
    if not model.compatible(truth):
        return dict(compatible=False)
    def query(w,a):
        return int(truth[w,a])
    def certified(method):
        started = perf_counter()
        labels,events=method()
        if not np.array_equal(labels,truth) or len(events) != len({(w,a) for w,a,_,_ in events}):
            raise AssertionError('Wrong terminal bits or repeated query')
        return dict(calls=len(events),trace=events,stages=dict(Counter(x[3] for x in events)),replay_s=perf_counter()-started)
    def gbs():
        session = Session(model,query)
        return session.gbs(),session.events
    policies = dict(local_bayes=certified(lambda:local_bayes(model,query)),shared_gbs=certified(gbs))
    if thresh is not None:
        policies['dedicated']=certified(lambda:bisection(model,query,thresh))
        policies['independent_bisection']=certified(lambda:independent_bisection(model,query,thresh))
    start=perf_counter()
    local_min = min_local_certificate(model,truth)
    joint = min_joint_certificate(model,truth)
    winner_joint = min_joint_certificate(model,truth,priorities)
    independent = Model(np.zeros((model.worlds, model.actions, 1), dtype=np.int8), np.ones(1), model.eligible)
    independent.local = np.einsum('h,hap->ap',model.weights,model.local)[None,:,:]
    winner_local = min_joint_certificate(independent,truth,priorities)
    if not joint['minimum'] <= min(p['calls'] for p in policies.values()) or joint['minimum'] > local_min:
        raise AssertionError('A replay violated the ex-post lower bound')
    return dict(compatible=True,policies=policies,exact_ex_post_joint=joint,exact_ex_post_local=local_min,
                exact_winner_joint=winner_joint,exact_winner_local=winner_local,certificate_s=perf_counter()-start)


def run_case(job):
    data,entry,samples = job
    started=perf_counter()
    packet=read_case(data,entry)
    case=PublicCase.from_record(packet)
    build=perf_counter()
    unions,per_tick=union_grid(case)
    inner,_=union_grid(case,-EPS)
    outer,_=union_grid(case,EPS)
    nominal=atomize(unions,unions)
    guard=atomize(inner,outer)
    models=[Model(atoms,weights,case.eligible) for atoms,weights,_ in (nominal,guard)]
    geometry_s=perf_counter()-build
    classifications=[[kind(u) for u in row] for row in unions]
    thresholds=[[threshold(u) for u in row] for row in unions]
    monotone = [all(row[a] is not None for row in thresholds) for a in range(len(case.paths))]
    perfect = bool(all(monotone) and case.eligible.all())
    threshold_words=[tuple(sorted(w[a] for w in thresholds)) for a in range(len(case.paths))] if perfect else []
    shared_strict = (perfect and len(set(threshold_words))==1 and len(set(threshold_words[0]))==len(thresholds))
    f_guard_exact = bool(all(inner[w][a] == outer[w][a] for w,a in product(range(6),range(len(case.paths))) if case.eligible[a]))
    coverage=dict(nominal_cells=dict(Counter(k for row in classifications for k in row)),
                  nominal_eligible_cells=dict(Counter(k for row in classifications for a,k in enumerate(row) if case.eligible[a])),
                  guarded_inner_cells=dict(Counter(kind(u) for row in inner for u in row)),
                  guarded_outer_cells=dict(Counter(kind(u) for row in outer for u in row)),
                  all_columns_are_prefix_geometry=all(monotone),all_columns_route_eligible=bool(case.eligible.all()),
                  pure_nominal_threshold_theorem=perfect, identical_strict_value_levels=bool(shared_strict),
                  guarded_exact_without_collar=f_guard_exact,monotone_actions=sum(monotone),
                  eligible_monotone_actions=int(sum(bool(x and ok) for x,ok in zip(monotone,case.eligible))),
                  eligible_actions=int(case.eligible.sum()))
    truth=np.asarray(packet['native_methods']['exhaustive']['values'],int)
    if truth.shape != (6,len(case.paths)) or not np.isin(truth,[0,1]).all() or truth.size!=entry['worlds']*entry['actions']:
        raise ValueError('Unexpected measured label table')
    order=np.lexsort((np.arange(len(case.paths)),-case.paths[:,-1,0]))
    priorities=np.argsort(order)
    out_nominal=query_methods(models[0],truth,thresholds,priorities)
    out_guard=query_methods(models[1],truth,thresholds if f_guard_exact else None,priorities)
    bound=case.paths.shape[0]+math.ceil(math.log2(1+case.paths.shape[0]*(len(thresholds)-1))) if perfect else None
    tight=case.paths.shape[0]+math.ceil(math.log2(len(thresholds))) if shared_strict else None
    if (bound is not None and out_nominal['compatible'] and
        (out_nominal['policies']['dedicated']['calls'] > (tight if tight is not None else bound) or
         out_nominal['policies']['dedicated']['stages'].get('exact_gap_general_fallback',0) > 0)):
        raise AssertionError('A pure prefix case violated the analytic bound')
    local_bound=len(case.paths)*math.ceil(math.log2(1+len(unions))) if perfect else None
    if local_bound is not None and out_nominal['compatible'] and out_nominal['policies']['independent_bisection']['calls']>local_bound:
        raise AssertionError('Independent bisection exceeded its worst-case cap')
    # The actual gap and full foreground are consulted only in the audit,
    # after all policy queries on the opaque native bit callback completed.
    verif=perf_counter()
    audited=true_gap_audit(packet,case,unions,inner,outer,truth)
    sat=independent_checks(case,unions,per_tick,np.random.default_rng(int(entry['sha256'][:8],16)),samples)
    examples=[]
    for w,a in product(range(len(unions)),range(len(case.paths))):
        if thresholds[w][a] is None or classifications[w][a].startswith('singleton'):
            examples.append(dict(world=w,action=a,kind=classifications[w][a],eligible=bool(case.eligible[a]),
                         displacement=case.displacement[w].astype(float).tolist(),path=case.paths[a].astype(float).tolist(),
                         time_intervals=[None if q is None else list(map(float,q)) for q in per_tick[w][a]],
                         union=[list(map(float,q)) for q in unions[w][a]]))
    return dict(case=entry['case'],recording=packet['recording'],corpus=packet['corpus'],split=entry['split'],
                actions=len(case.paths),raw_actions=len(packet['aliases']),worlds=len(unions),
                output_bits=int(truth.size),true_failures=int(truth.sum()),true_all_fail_columns=int(truth.all(axis=0).sum()),
                known_length=case.length,known_width=case.width,coverage=coverage,nominal_intervals=interval_data(unions),
                guarded_inner_intervals=interval_data(inner),guarded_outer_intervals=interval_data(outer),
                nominal_atoms=len(nominal[2]), guarded_atoms=len(guard[2]),nominal_signatures=len(models[0].weights),
                guarded_signatures=len(models[1].weights),threshold_universal_bound=bound,common_strict_bound=tight,
                independent_bisection_bound=local_bound,
                nominal=out_nominal,millimetre_guard=out_guard,offline_true_gap_audit=audited,independent_sat=sat,
                counterexamples=examples,geometry_s=geometry_s,independent_verification_s=perf_counter()-verif,
                timer_wall_s=perf_counter()-started)


def self_test():
    displacements=np.zeros((6,17),dtype=F)
    paths=np.zeros((3,17,3),dtype=F)
    paths[:,1:,1]=F(20)
    paths[0,1]=[5,0,0]
    paths[0,2]=[15,0,0]
    paths[1,1]=[F('-3.5'),0,0]
    paths[2,1]=[F('1.5'),0,0]
    toy=PublicCase(paths,displacements,4.,2.,np.ones(3,bool))
    u,per_tick=union_grid(toy)
    assert u[0][0] == [(F('1.5'),F('8.5')),(F('11.5'),F('18.5'))]
    assert u[0][1] == [(F(0),F(0))] and u[0][2] == [(F(0),F(5))]
    checks=independent_checks(toy,u,per_tick,np.random.default_rng(123),30)
    for mode, dimensions in (('common',(6,8)),('different',(4,3))):
        w,a=dimensions
        grid=[[F(2*(wi+1) if mode=='common' else (ai+1)+wi*(a+1)) for ai in range(a)] for wi in range(w)]
        gs=[[[(LOW,g)] for g in row] for row in grid]
        st,weights,atoms=atomize(gs,gs);m=Model(st,weights,np.ones(a,bool))
        if mode=='common':
            truth=np.array([[int(g>=7) for g in row] for row in grid])
            assert min_joint_certificate(m,truth,range(a))['minimum']==1
            local=Model(np.zeros((w,a,1),np.int8),np.ones(1),np.ones(a,bool))
            local.local=np.einsum('h,hap->ap',m.weights,m.local)[None]
            assert min_joint_certificate(local,truth,range(a))['minimum']==a
        possible=[]
        for h in range(st.shape[2]):
            for bg in product((0,1),repeat=a):
                possible.append(((st[:,:,h]>0)|np.asarray(bg)[None,:]).astype(int))
        # Exhaust all small distinct-level tables and a deterministic spread of
        # common 6x8 tables. The theoretical check covers the full count bound.
        cases=np.unique(possible,axis=0)
        if mode=='common':
            cases=cases[np.linspace(0,len(cases)-1,96,dtype=int)]
        cap=a+math.ceil(math.log2(w if mode=='common' else 1+a*(w-1)))
        maximum=0
        for y in cases:
            got,events=bisection(m,lambda i,j:int(y[i,j]),grid)
            assert np.array_equal(got,y) and len(events)<=cap
            assert all(e[3]!='exact_gap_general_fallback' for e in events)
            maximum=max(maximum,len(events))
        checks[mode]=dict(tables=len(cases),max_calls=maximum,proved_cap=cap)
    return dict(singleton_retained=True,known_nonmonotone_union=interval_data(u)[0][0],checks=checks)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--data',type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--split',choices=('development','confirmation'),default='confirmation')
    ap.add_argument('--limit',type=int)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--sat-samples',type=int,default=12)
    args=ap.parse_args()
    if args.self_test:
        result=self_test()
        if args.output:
            write(args.output,result)
        print(json.dumps(result),flush=True)
        return
    if args.data is None or args.output is None or min(args.workers,args.sat_samples)<1:
        ap.error('Scoring requires --data, --output, positive workers and SAT checks')
    if args.output.exists():
        ap.error('Choose a new output directory')
    man=read(args.data/'manifest.json')
    cases=[e for e in man['cases'] if e['split']==args.split]
    if len(cases)!=man['expected'][args.split] or len({r['case'] for r in cases})!=len(cases):
        raise ValueError('The input cohort has missing or duplicate cases')
    cases=cases[:args.limit]
    args.output.mkdir(parents=True,exist_ok=False)
    specs=[(args.data,e,args.sat_samples) for e in cases]
    receipt=dict(input_manifest_sha256=sha256((args.data/'manifest.json').read_bytes()).hexdigest(),
                 code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),split=args.split,
                 expected_cohort=man['expected'][args.split],selected_cases=len(cases),workers=args.workers,
                 anonymous_case_ids=[e['case'] for e in cases],sat_samples_per_cell=args.sat_samples,
                 public_dimensions_only=True,gap_m=[0,100],background_prior=.5,clipped_guard_m=.001)
    write(args.output/'binding.json',receipt)
    started=perf_counter()
    def publish(row):
        write(args.output/(row['case']+'.json'),row)
        print(row['case'],row['recording'],row['coverage']['pure_nominal_threshold_theorem'],
              {k:v['calls'] for k,v in row['nominal'].get('policies',{}).items()},flush=True)
    if args.workers==1:
        for j in specs:
            publish(run_case(j))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in as_completed(pool.submit(run_case,j) for j in specs):
                publish(res.result())
    write(args.output/'COMPLETE.json',{**receipt,'wall_s':perf_counter()-started})


if __name__=='__main__':
    main()
