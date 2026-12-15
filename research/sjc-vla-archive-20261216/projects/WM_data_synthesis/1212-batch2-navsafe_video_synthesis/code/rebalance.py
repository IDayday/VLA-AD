"""Reassign unrendered decisions across events while keeping the accepted pilots and strict quotas."""

from bisect import bisect_left
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from source_spacing import BACKFILL_GAP_US, CROSS_CATEGORY_GAP_US, SAME_CATEGORY_GAP_US, case_spacing


def rebalance(candidates, categories, count, existing, locked_ids, *, seconds=120,
              close_to_frozen=(), strata=()):
    case_spacing(existing)
    reference = {(case['event']['kind'], case['token']):case for case in existing}
    if (len(reference) != len(existing) or len({r['token'] for r in existing}) != len(existing)
            or not locked_ids <= {row['sample_id'] for row in existing}):
        raise ValueError('Existing cohort is inconsistent with the locked pilot IDs')
    # Keep the precise approved event geometry and any improved trajectory.
    available = dict(reference)
    for code in categories:
        for row in candidates[code]:
            available.setdefault((code, row['token']), row)
    rows = list(available.values())
    size = len(rows)
    by_category = defaultdict(list)
    by_recording = defaultdict(list)
    by_kind = defaultdict(list)
    previous = Counter()
    strict = Counter()
    lower = np.zeros(size*2)
    upper = np.ones(size*2)
    for i, row in enumerate(rows):
        code = row['event']['kind']
        by_category[code].append(i)
        by_recording[row['session']].append(i)
        by_kind[row['session'],code].append(i)
        if i < len(existing):
            previous[code] += 1
            strict[code] += row.get('allocation_spacing_us') != BACKFILL_GAP_US
            if row['sample_id'] in locked_ids:
                lower[i] = 1

    # First half of variables selects decisions. The second half marks the
    # subset satisfying the preferred four-second separation.
    rid, cid, values, lo, hi = [], [], [], [], []

    def constraint(indices, minimum, maximum, coefficients=None):
        rid.extend([len(lo)] * len(indices))
        cid.extend(indices)
        values.extend([1.] * len(indices) if coefficients is None else coefficients)
        lo.append(minimum)
        hi.append(maximum)

    def exclude_close(groups, gap, offset=0):
        for group in groups.values():
            ordered = sorted(group, key=lambda i:rows[i]['t0_us'])
            times = [rows[i]['t0_us'] for i in ordered]
            last_end = -1
            for start, timestamp in enumerate(times):
                end = bisect_left(times, timestamp + gap, start + 1)
                if end > start+1 and end > last_end:
                    constraint([offset+i for i in ordered[start:end]], 0, 1)
                    last_end = end

    for code, indices in by_category.items():
        constraint(indices, previous[code], count)
        constraint([i+size for i in indices], strict[code], count)
    for i in range(size):
        constraint([i, i+size], 0, 1, [1., -1.])
        if rows[i]['sample_id'] in close_to_frozen:
            upper[i+size]=0
    for ids,minimum,maximum in strata:
        group=[i for i,row in enumerate(rows) if row['sample_id'] in ids]
        constraint(group,minimum,maximum)
    exclude_close(by_recording, BACKFILL_GAP_US)
    exclude_close(by_recording, CROSS_CATEGORY_GAP_US, size)
    exclude_close(by_kind, SAME_CATEGORY_GAP_US)
    matrix = coo_matrix((values, (rid, cid)), shape=(len(lo), 2*size)).tocsc()
    # Rewards are ordered by total fulfilled quota, four-second slots and reuse.
    maximum = count * len(categories)
    reward = np.ones(2*size)
    reward[:size] = maximum + 2
    reward[:len(existing)] += .9 / (maximum+1)
    reward[:size] += np.array([r['selected']['native_metrics']['pdm_score'] for r in rows]) * .1/(maximum+1)
    result = milp(-reward, integrality=np.ones(2*size), bounds=Bounds(lower,upper),
                  constraints=LinearConstraint(matrix,lo,hi),
                  options={'time_limit':float(seconds),'mip_rel_gap':0.000001})
    if result.x is None:
        raise RuntimeError(f'No feasible allocation returned: {result.message}')
    solution = np.rint(result.x).astype(int)
    actual = matrix @ solution
    if np.any(actual<lo) or np.any(actual>hi) or np.any(solution<lower) or np.any(solution>upper):
        raise ValueError('Rounded allocation fails occupancy or retention checks')
    chosen = defaultdict(list)
    cities = defaultdict(Counter)
    for i in np.flatnonzero(solution[:size]):
        row = rows[i]
        code = row['event']['kind']
        spacing = CROSS_CATEGORY_GAP_US if solution[i+size] else BACKFILL_GAP_US
        chosen[code].append(dict(row, allocation_spacing_us=spacing))
        cities[code][row['map']] += 1
    proof = dict(status=result.message, prior=len(existing), prior_strict=sum(strict.values()),
                 retained=int(solution[:len(existing)].sum()), primary=int(solution[size:].sum()),
                 final=int(solution[:size].sum()), pinned=len(locked_ids))
    return chosen, cities, proof
