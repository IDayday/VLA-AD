"""Reuse the fixed human reference inside one native V2 candidate-label call.

The official evaluator still runs each candidate and its PDM reference. Its
human-filter branch has one proposal, whereas the candidate branch has two.
All cached values belong to one immutable MetricCache and one oracle call.
"""
from copy import deepcopy

import numpy as np


class _Proxy:
    def __init__(self, original, memo):
        self._original = original
        self._memo = memo

    def __getattr__(self, name):
        return getattr(self._original, name)


class _Simulator(_Proxy):
    def simulate_proposals(self, states, initial_ego_state):
        memo = self._memo
        if memo.human_traffic_borrowed:
            raise RuntimeError('cached human traffic must reach its cached scorer first')
        memo.human = len(states) == 1 and memo.seen_candidate
        if not memo.human:
            memo.seen_candidate = len(states) == 2
            memo.stats['candidate_simulations'] += 1
            return self._original.simulate_proposals(states, initial_ego_state)
        values = np.ascontiguousarray(states)
        signature = (values.shape, values.dtype.str, values.tobytes(), id(initial_ego_state))
        if signature != memo.signature:
            memo.signature = signature
            memo.values.clear()
        return memo.obtain('human_simulation',
            lambda: self._original.simulate_proposals(states, initial_ego_state))


class _Traffic(_Proxy):
    def simulate_environment(self, states, metric_cache):
        memo = self._memo
        if memo.human and metric_cache is memo.context:
            if 'human_scoring' in memo.values:
                # The immediately following scorer returns its cached result
                # and does not inspect these tracks. Keep the normal object
                # type without copying an unused, large agent graph.
                if memo.human_traffic_borrowed:
                    raise RuntimeError('preserve a pending cached human scorer')
                memo.human_traffic_borrowed = True
                memo.stats['human_traffic_reused'] += 1
                memo.stats['human_traffic_deepcopy_skipped'] += 1
                return memo.values['human_traffic']
            return memo.obtain('human_traffic',
                lambda: self._original.simulate_environment(states, metric_cache))
        memo.human = False
        memo.stats['candidate_traffic_calls'] += 1
        return self._original.simulate_environment(states, metric_cache)


class _Scorer(_Proxy):
    def score_proposals(self, states, *args, **kwargs):
        memo = self._memo
        if memo.human_traffic_borrowed:
            if not memo.human or len(states) != 1:
                raise RuntimeError('borrowed human traffic cannot enter native candidate scoring')
            # A missing cache raises before any original scorer can consume
            # the borrowed tracks. Returned score tables remain copied.
            result = memo.obtain('human_scoring', None)
            memo.human_traffic_borrowed = False
            memo.human = False
            return result
        if memo.human and len(states) == 1:
            result = memo.obtain('human_scoring',
                lambda: self._original.score_proposals(states, *args, **kwargs))
            memo.human = False
            return result
        memo.stats['candidate_scoring_calls'] += 1
        return self._original.score_proposals(states, *args, **kwargs)


class HumanReferenceMemo:
    def __init__(self, context, simulator, scorer, traffic):
        self.context = context
        self.human = False
        self.seen_candidate = False
        self.human_traffic_borrowed = False
        self.signature = None
        self.values = {}
        self.stats = dict(candidate_simulations=0, candidate_traffic_calls=0,
            candidate_scoring_calls=0, human_simulation_computed=0,
            human_simulation_reused=0, human_traffic_computed=0,
            human_traffic_reused=0, human_traffic_deepcopy_skipped=0,
            human_scoring_computed=0, human_scoring_reused=0)
        self.simulator = _Simulator(simulator, self)
        self.scorer = _Scorer(scorer, self)
        self.traffic = _Traffic(traffic, self)

    def obtain(self, role, compute):
        if role not in self.values:
            if compute is None:
                raise RuntimeError('the cached human scoring path must already exist')
            result = compute()
            self.values[role] = deepcopy(result)
            self.stats[role+'_computed'] += 1
            return result
        self.stats[role+'_reused'] += 1
        return deepcopy(self.values[role])
