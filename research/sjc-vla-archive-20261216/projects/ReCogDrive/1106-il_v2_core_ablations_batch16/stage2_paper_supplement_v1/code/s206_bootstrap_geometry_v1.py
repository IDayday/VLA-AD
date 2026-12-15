"""Finite session bootstrap of physical expert directions, with fixed cluster IDs."""
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
sys.path.insert(0, '/mnt/workspace/compute-pool')
sys.path.insert(0, str(B16 / 'frozen/train_v1'))
import b13_common


def ref(path):
    path = Path(path)
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def physical(delta, basis, labels, canonical, D0):
    projected = delta @ basis
    out = np.full((len(canonical), 384), np.nan)
    valid = np.zeros(len(canonical), bool)
    counts = np.zeros(len(canonical), np.int64)
    for slot, cluster in enumerate(canonical):
        values = projected[labels == cluster]
        counts[slot] = len(values)
        if not len(values):
            continue
        mean = (values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)).mean(0)
        norm = np.linalg.norm(mean)
        if norm <= 1e-12:
            continue
        vector = 2 * D0 * np.sqrt(384.) * (mean / norm) @ basis.T
        vector *= min(1., 2 * D0 / np.sqrt(np.square(vector).mean()))
        out[slot] = vector
        valid[slot] = True
    return out, valid, counts


def main(smoke=False):
    b13_common.TASKROOT = ROOT
    b13_common.environment('S2_06_bootstrap', 'v2')
    import torch
    torch.set_num_threads(1)
    from b13_expert_fit import modules
    geo, _ = modules()
    baseline = b13_common.read(B16 / 'resources/NEW_BASELINE.json')
    pack = b13_common.read(baseline['pairs']['path'])
    data = np.load(pack['artifact']['path'])
    original = pickle.loads(Path(b13_common.read(baseline['fit']['path'])['artifact']['path']).read_bytes())
    delta = data['teacher'].astype(np.float64) - data['base'].astype(np.float64)
    f, s = data['base'].astype(np.float64), data['teacher'].astype(np.float64)
    labels = original['cluster']['labels']
    canonical = b13_common.read(baseline['selection']['path'])['permutations']['-1']
    sessions = np.asarray([row['session'] for row in pack['rows']])
    unique = np.unique(sessions)
    rng = np.random.default_rng(2026110860)
    draws = rng.integers(0, len(unique), (64, len(unique)))
    space = geo.fit_space(f, s, np.sqrt(np.square(delta).mean(1)), 'D', 'valid_shared384', 48)
    basis = space['basis']
    assert np.max(abs(basis @ basis.T - original['basis'] @ original['basis'].T)) < 1e-8
    dimensions = [16, 48, 384]
    references, valid_refs = [], []
    for dimension in dimensions:
        B = np.eye(384) if dimension == 384 else basis[:, :dimension]
        value, valid, _ = physical(delta, B, labels, canonical, baseline['D0'])
        assert valid.all()
        references.append(value); valid_refs.append(valid)
    references = np.asarray(references)
    # Invariance to a sign change of coordinate basis; only physical vectors matter.
    opposite, _, _ = physical(delta, -basis, labels, canonical, baseline['D0'])
    assert np.max(abs(opposite - references[1])) < 1e-12
    folder = ROOT / ('resources/S206_smoke' if smoke else 'analysis/S206_bootstrap')
    folder.mkdir(parents=True, exist_ok=False)
    values, valid_rows, counts, rank = [], [], [], []
    count = 1 if smoke else 64
    started = time.monotonic()
    for iteration in range(count):
        ix = np.concatenate([np.flatnonzero(sessions == unique[j]) for j in draws[iteration]])
        d = delta[ix]
        fit = geo.fit_space(f[ix], s[ix], np.sqrt(np.square(d).mean(1)), 'D', 'valid_shared384', 48)
        assert fit['status'] == 'VALID_SPACE', fit
        row, valid, support = [], [], []
        for dimension in dimensions:
            B = np.eye(384) if dimension == 384 else fit['basis'][:, :dimension]
            value, ok, n = physical(d, B, labels[ix], canonical, baseline['D0'])
            row.append(value); valid.append(ok); support.append(n)
        values.append(row); valid_rows.append(valid); counts.append(support)
        rank.append(len(ix))
        if not smoke:
            from poollib.monitor import progress
            progress(iteration + 1, 64, 'B16_S2_bootstrap')
    values = np.asarray(values); valid_rows = np.asarray(valid_rows)
    norm = np.linalg.norm(values, axis=-1)
    reference_norm = np.linalg.norm(references, axis=-1)
    cosine = (values * references[None]).sum(-1) / (norm * reference_norm[None])
    angles = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    rows = []
    for j, dimension in enumerate(dimensions):
        keep = valid_rows[:, j]
        a = angles[:, j][keep]
        rms = np.sqrt(np.square(values[:, j][keep]).mean(-1))
        assert np.max(abs(rms - 2 * baseline['D0'])) < 1e-10
        pairwise = []
        for k in range(32):
            v = values[:, j, k][keep[:, k]]
            if len(v) >= 2:
                cos = (v @ v.T) / (np.linalg.norm(v, axis=1)[:, None] * np.linalg.norm(v, axis=1)[None])
                pairwise.extend(np.rad2deg(np.arccos(np.clip(cos[np.triu_indices(len(v), 1)], -1, 1))).tolist())
        rows.append(dict(dimension=dimension, valid_expert_draws=int(keep.sum()),
                         missing_expert_draws=int((~keep).sum()),
                         angle_to_full_reference_median=float(np.median(a)),
                         angle_to_full_reference_P90=float(np.quantile(a, .9)),
                         pairwise_angle_median=None if not pairwise else float(np.median(pairwise)),
                         maximum_RMS_error=float(np.max(abs(rms - 2 * baseline['D0'])))))
    artifact = folder / 'BOOTSTRAP.npz'
    np.savez(artifact, draws=draws[:count], sessions=unique, physical=values,
             valid=valid_rows, support=np.asarray(counts), samples=np.asarray(rank),
             reference=references, angles_to_reference=angles)
    b13_common.atomic(folder / 'COMPLETE.json', dict(
        status='PASS_B16_S2_BOOTSTRAP_DSW_MATH' if smoke else 'COMPLETE_B16_S2_SESSION_BOOTSTRAP_GEOMETRY',
        seed=2026110860, resamples=count, dimensions=dimensions, rows=rows,
        source_pairs=baseline['pairs'], source_fit=baseline['fit'], artifact=ref(artifact),
        seconds=time.monotonic() - started, original_cluster_members_fixed=True,
        repeated_sessions_not_redrawn_for_missing_clusters=True,
        sign_invariant_physical_comparison=True, no_G_or_A_or_F_run=True,
        not_a_driving_performance_result=True), True)
    print('S206_BOOTSTRAP_FINISHED', smoke, rows, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--smoke', action='store_true')
    main(parser.parse_args().smoke)
