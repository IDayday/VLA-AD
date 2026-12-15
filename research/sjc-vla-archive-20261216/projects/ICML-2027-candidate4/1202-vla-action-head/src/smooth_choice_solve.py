"""Certify what a continuous minimizer of a smooth distance-preference loss can select."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
from time import monotonic
from uuid import uuid4
import warnings

import numpy as np
from scipy.optimize import linprog, minimize, OptimizeWarning
from scipy.special import expit
import torch

from adaptive_metric_data import MENU, PROTOCOLS, box, edges, embed, load_design
from continuous_ranking_cell_data import WSCALE, competitors, exact_cell
from direct_actor import coordinates
from features_data import TASK
from features_pack import sha
from ranking_decision_cost import choose_pairs


LOSSES = ('all_edge_softplus', 'hard16_softplus', 'hard16_regression')
LOCK = TASK / 'records/smooth-decision-lock.json'
CONTRACT = TASK / 'research/smooth-decision-contract.md'
LOW, HIGH = box()
MID = (LOW + HIGH) / 2
RAD = (HIGH - LOW) / 2
FIXED = np.array([WSCALE])
GROUP = np.zeros(32, dtype=int)
TINY = 1e-5


def frozen_contract():
    digest = sha(CONTRACT)
    if json.loads(LOCK.read_text())['sha256'] != digest:
        raise ValueError('The registered smooth-decision study has changed')
    return digest


def select_hard_indices(poses, q):
    with torch.inference_mode():
        points = coordinates(torch.as_tensor(poses, dtype=torch.float32))
        values = torch.as_tensor(q, dtype=torch.float32)
        i, j = torch.triu_indices(len(q), len(q), 1)
        distance = (points[i] - points[j]).norm(dim=-1).clamp_min(.03)
        pressure = (values[i] - values[j]).abs() / (distance + .22)
        pick = pressure.topk(min(16, len(i))).indices
        return np.stack((i[pick].numpy(), j[pick].numpy()), axis=1)


def affine(points, left, right, floor):
    # e(z) = (D_left(z) - D_right(z)) / separation = slope @ z + intercept.
    difference = points[right] - points[left]
    length = np.maximum(np.linalg.norm(difference, axis=1), floor)
    if np.any(length == 0):
        raise ValueError('Remove tautological planes before normalization')
    slope = difference / length[:, None]
    intercept = -np.sum(slope * ((points[left] + points[right]) / 2), axis=1)
    return slope, intercept


class Preference:
    def __init__(self, points, q, hard, loss):
        self.loss = loss
        if loss == 'all_edge_softplus':
            i, j, _ = edges(points, q)
        else:
            i, j = hard.T
        self.slope, self.offset = affine(points, i, j, 0 if loss == 'all_edge_softplus' else .03)
        self.gap = q[i] - q[j]

    def evaluate(self, z):
        if not len(self.gap):
            return 0., np.zeros(len(z))
        errors = self.slope @ z + self.offset
        if self.loss == 'hard16_regression':
            residual = -errors - .75 * self.gap
            absolute = np.abs(residual)
            huber = np.where(absolute < .25, 2 * residual**2, absolute - .125)
            logits = -errors / .1125
            target = expit(self.gap / .15)
            values = huber + .25 * (np.logaddexp(0., logits) - target * logits)
            slopes = -np.clip(residual / .25, -1, 1) - (.25 / .1125) * (expit(logits) - target)
        else:
            orientation = np.sign(self.gap) / .25
            weights = np.abs(self.gap) / math.log(2)
            logits = orientation * errors
            values = weights * np.logaddexp(0., logits)
            slopes = weights * orientation * expit(logits)
        return float(np.mean(values)), slopes @ self.slope / len(values)


def cell_planes(points, index):
    if index is None:
        return np.empty(0, dtype=int), np.empty((0, points.shape[1])), np.empty(0)
    other = competitors(points, index)
    matrix, bias = affine(points, np.full(len(other), index), other, 0.)
    return other, matrix, bias


def cell_contains(points, index, z):
    return (z is not None and np.isfinite(z).all() and (z >= LOW).all() and (z <= HIGH).all()
            and (index is None or exact_cell(points, index, z, FIXED, GROUP)))


def repair_primal(points, index, point):
    z = np.clip(point, LOW, HIGH)
    if cell_contains(points, index, z):
        return z
    anchor = points[index]
    if not cell_contains(points, index, anchor):
        return None
    for weight in (1e-10, 1e-8, 1e-6, 1e-4, .01, 1.):
        trial = (1 - weight) * z + weight * anchor
        if cell_contains(points, index, trial):
            return trial
    return anchor


def upper_value(value):
    return value + 1e-9 * (1 + abs(value))


def lower_record(model, points, index, point, active=True):
    other, cell, bias = cell_planes(points, index)
    f, gradient = model.evaluate(point)
    gamma = np.zeros(len(other))
    if active and len(other) and np.any(gradient):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', OptimizeWarning)
            dual = linprog(gradient, A_ub=cell, b_ub=-bias, bounds=list(zip(LOW, HIGH)),
                           method='highs', options={'threads': 1, 'dual_feasibility_tolerance': 1e-9})
        if dual.success:
            gamma = np.maximum(-dual.ineqlin.marginals, 0.)
    linear = gradient + gamma @ cell
    bound = f - gradient @ point + gamma @ bias + np.minimum(linear * LOW, linear * HIGH).sum()
    guard = 1e-8 * (1 + abs(f) + max(np.max(np.abs(LOW)), np.max(np.abs(HIGH)))
                    * (1 + np.sum(gamma) + np.sum(np.abs(gradient))))
    keep = gamma > 0
    return {'index': index, 'tangent': point.tolist(), 'gamma_ids': other[keep].tolist(),
            'gamma': gamma[keep].tolist(), 'lower': float(max(0, bound - guard)),
            'primal': None, 'upper': None}


def add_upper(record, model, points, z):
    if cell_contains(points, record['index'], z):
        value = upper_value(model.evaluate(z)[0])
        if record['upper'] is None or value < record['upper']:
            record.update(primal=z.tolist(), upper=value)


def optimize(model, points, index, starting, global_tangent=None, second_pass=False):
    other, matrix, bias = cell_planes(points, index)
    def objective(y):
        value, gradient = model.evaluate(MID + RAD * y)
        return value, gradient * RAD
    constraints = []
    if len(other):
        scaled = matrix * RAD
        intercept = bias + matrix @ MID
        constraints = [{'type': 'ineq', 'fun': lambda y: -intercept - scaled @ y,
                        'jac': lambda _: -scaled}]
    method = 'SLSQP' if constraints or second_pass else 'L-BFGS-B'
    options = ({'maxiter': 360 if second_pass else 180, 'ftol': 3e-14 if second_pass else 2e-12} if method == 'SLSQP' else
               {'maxiter': 400, 'ftol': 1e-15, 'gtol': 2e-9, 'maxcor': 24, 'maxls': 35})
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Values in x were outside bounds')
        fit = minimize(objective, np.clip((starting - MID) / RAD, -1, 1), method=method,
                       jac=True, bounds=[(-1., 1.)] * 32, constraints=constraints, options=options)
    point = np.clip(MID + RAD * fit.x, LOW, HIGH)
    if not np.isfinite(point).all():
        point = np.clip(starting, LOW, HIGH)
    record = lower_record(model, points, index, point)
    if global_tangent is not None and record['lower'] < global_tangent['lower']:
        record = {**global_tangent, 'index': index, 'upper': None, 'primal': None}
    add_upper(record, model, points, repair_primal(points, index, point))
    add_upper(record, model, points, repair_primal(points, index, starting))
    return record, int(fit.nit), int(fit.status)


def solve_function(points, q, hard, physical, loss):
    model = Preference(points, q, hard, loss)
    physics = [model.evaluate(z)[0] for z in physical]
    best_physical = int(np.argmin(physics))
    base, nit, status = optimize(model, points, None, physical[best_physical])
    add_upper(base, model, points, physical[best_physical])
    if base['upper'] - base['lower'] > 3e-6:
        refined, steps, code = optimize(model, points, None, np.asarray(base['primal']), second_pass=True)
        nit += steps
        status = max(status, code)
        if refined['lower'] > base['lower']:
            add_upper(refined, model, points, np.asarray(base['primal']))
            base = refined
        else:
            add_upper(base, model, points, np.asarray(refined['primal']))
    permitted = list(map(int, np.flatnonzero(q >= q.max() - .05)))
    origin = np.array(base['primal'])
    order = sorted(permitted, key=lambda j: np.sum((origin - points[j])**2))
    cells = {}
    converged_high = False
    for index in order:
        if converged_high or cell_contains(points, index, origin):
            cell = {**base, 'index': index, 'upper': None, 'primal': None}
            add_upper(cell, model, points, origin)
            add_upper(cell, model, points, points[index])
        else:
            cell, steps, code = optimize(model, points, index, points[index], base)
            nit += steps
            status = max(status, code)
            # A restricted optimum can also furnish a tighter tangent for the unrestricted box.
            tangent = np.asarray(cell['tangent'])
            global_from_cell = lower_record(model, points, None, tangent)
            if global_from_cell['lower'] > base['lower']:
                add_upper(global_from_cell, model, points, np.asarray(base['primal']))
                base = global_from_cell
            if (cell['primal'] is not None and cell['upper'] - cell['lower'] > 3e-5
                    and cell['lower'] < base['upper'] + .011):
                refined, steps, code = optimize(model, points, index, np.asarray(cell['primal']),
                                                base, second_pass=True)
                nit += steps
                status = max(status, code)
                source = refined if refined['lower'] > cell['lower'] else cell
                for candidate in (cell, refined):
                    if candidate['primal'] is not None:
                        add_upper(source, model, points, np.asarray(candidate['primal']))
                cell = source
        cells[index] = cell
        if cell['upper'] is not None:
            add_upper(base, model, points, np.asarray(cell['primal']))
            if cell['upper'] - base['lower'] <= TINY:
                converged_high = True
    return {'loss': loss, 'hard_edges': [] if loss == 'all_edge_softplus' else hard.tolist(),
            'global': base, 'high_cells': [cells[j] for j in sorted(cells)],
            'physical_upper': upper_value(physics[best_physical]), 'physical_index': best_physical,
            'bounds_info': {'total_iterations': nit, 'largest_optimizer_status': status,
                            'all_physical_in_box': bool(((physical >= LOW) & (physical <= HIGH)).all())}}


def scene(payload):
    job, poses, actual = payload
    physical = embed(actual)
    results = []
    for protocol in PROTOCOLS:
        q = job['scores'][protocol].astype(float)
        hard = select_hard_indices(poses, q)
        for loss in LOSSES:
            fit = solve_function(job['points'], q, hard, physical, loss)
            results.append({k: job[k] for k in ('row', 'token', 'session', 'pair_id')} |
                           {'protocol': protocol} | fit)
    return results


def subset(jobs, size):
    pairs = sorted({j['pair_id'] for j in jobs})
    if size == 4:
        return [pairs[0], pairs[-1]]
    if size == 256:
        return sorted(choose_pairs(jobs, 128)[0])
    if size != 2048 or len(jobs) != size:
        raise ValueError('Unexpected smooth decision panel')
    return pairs


def run(args):
    contract = frozen_contract()
    out = args.root.resolve()
    if out.parent != TASK/'runtime' or not out.name.startswith('smooth-choice-'):
        raise ValueError('Choose a new project-local smooth-decision results folder')
    out.mkdir(exist_ok=True)
    file = out/f'shard-{args.shard:03d}.jsonl.gz'
    meta = out/f'shard-{args.shard:03d}.json'
    wfile = args.physical/'witness.npz'
    footprint = sha(wfile)
    physical_meta = json.loads((args.physical/'complete.json').read_text())
    if physical_meta['witness_sha256'] != footprint or physical_meta['contract_sha256'] != contract:
        raise ValueError('Physical witnesses are not bound to this experiment')
    jobs, _ = load_design()
    pairs = np.array_split(subset(jobs, args.panel_scenes), args.shards)[args.shard]
    jobs = sorted((j for j in jobs if j['pair_id'] in pairs), key=lambda j: j['row'])
    if not jobs or file.exists() or meta.exists():
        raise ValueError('Expected a nonempty, previously uncomputed shard')
    with np.load(MENU/'BANK.npz', allow_pickle=False) as bank, np.load(wfile, allow_pickle=False) as w:
        lookup = {int(row): i for i, row in enumerate(w['rows'])}
        poses = bank['poses']
        witness_poses, witness_tokens = w['poses'], w['tokens'].astype(str)
        payloads = []
        for j in jobs:
            idx = lookup[j['row']]
            if witness_tokens[idx] != j['token'] or witness_poses[idx].shape != (32, 8, 3):
                raise ValueError('Physical witness identity or shape differs')
            payloads.append((j, poses[j['ids']], witness_poses[idx]))
    torch.set_num_threads(1)
    start = monotonic()
    temp = file.with_name('.'+file.name+'-'+uuid4().hex)
    with gzip.open(temp, 'xt', compresslevel=4) as stream, ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(scene, payloads):
            for r in result:
                stream.write(json.dumps(r, allow_nan=False, separators=(',', ':'))+'\n')
    temp.rename(file)
    summary = {'shard': args.shard, 'shards': args.shards, 'panel_scenes': args.panel_scenes,
               'rows': [j['row'] for j in jobs], 'proofs_sha256': sha(file),
               'contract_sha256': contract, 'physical_sha256': footprint,
               'source_sha256': sha(Path(__file__)), 'seconds': monotonic()-start}
    meta.write_text(json.dumps(summary, indent=2)+'\n')
    print('Proofs published', args.shard, len(jobs), round(summary['seconds'], 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--physical', type=Path, default=TASK/'runtime/smooth-choice-physical')
    parser.add_argument('--panel-scenes', type=int, choices=(4, 256, 2048), required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    run(parser.parse_args())
