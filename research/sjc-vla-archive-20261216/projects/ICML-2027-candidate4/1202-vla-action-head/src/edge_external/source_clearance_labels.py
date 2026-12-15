"""Measure signed road-boundary clearance for already commanded NAVTRAIN candidates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import lzma
import multiprocessing
import os
from pathlib import Path
import pickle
import sys

import numpy as np

from gtrs_teacher_source import TASK, digest, read, utc, verify, write

OUT = TASK / 'runtime/edge-external/source-road-clearance'
DOC = TASK / 'research/edge-external-clearance-source.md'
SCALE = TASK / 'runtime/edge-scale-support'
PACK = SCALE / 'packed'
SOURCE = TASK / 'runtime/edge-full-controls/source-v1'
PDM = TASK.parents[1] / 'Alpamayo/1121-first-baselines/code/navsim_r2'
sys.path.insert(0, str(TASK / 'src'))
from score_navsim import BINDING, load_cohort


def key(x):
    return hashlib.sha256(f'road-clearance-panel-271228:{x}'.encode()).hexdigest()


def write_array(path, **arrays):
    tmp = path.with_suffix('.pending')
    with tmp.open('wb') as handle:
        np.savez(handle, **arrays)
    tmp.replace(path)


def choose(scores, token):
    high = scores.mean(-1).argmax()
    admitted = (np.max(scores[high] - scores, axis=1) <= .02) & (scores.min(-1) >= .85)
    slots = np.flatnonzero(admitted)
    if len(slots) < 2:
        return []
    values = scores[slots]
    _, group, sizes = np.unique(values, axis=0, return_inverse=True, return_counts=True)
    repeated = sizes[group] > 1
    if repeated.any():
        greatest = min(np.flatnonzero(repeated), key=lambda j: (-float(values[j].mean()), -int(sizes[group[j]]), int(slots[j])))
        preferred = set(slots[group == group[greatest]].tolist())
    else:
        preferred = set()
    final = sorted(slots.tolist(), key=lambda i: (i not in preferred, key(f'{token}:{i}')))
    return final[:4]


def plan():
    roster = OUT / 'roster.json'
    if roster.is_file():
        raise FileExistsError(roster)
    OUT.mkdir(exist_ok=True)
    signed = read(PACK / 'complete.json')
    basic = ('tokens', 'native-student', 'soft-student')
    for name in basic:
        verify(PACK / (name + '.npy'), signed['files'][name + '.npy'])
    tokens = np.load(PACK / 'tokens.npy', allow_pickle=False).astype(str)
    membership = np.load(SOURCE / 'token.npy', allow_pickle=False, mmap_mode='r')[np.load(SOURCE / 'fit-rows.npy')].astype(str)
    if len(tokens) != 72075 or not np.array_equal(tokens, membership):
        raise ValueError('Use the signed NAVTRAIN original FIT samples only')
    cases = load_cohort(BINDING.read_bytes(), 'TRAIN')
    hard = np.load(PACK / 'native-student.npy', allow_pickle=False, mmap_mode='r')
    groups = {}
    for index, token in sorted(enumerate(tokens.tolist()), key=lambda row: key(row[1])):
        case = cases[token]
        recording = case['log_name'].rsplit('_', 2)[0]
        options = groups.setdefault(recording, [])
        if len(options) >= 32:
            continue
        slots = choose(hard[index], token)
        if len(slots) >= 2:
            options.append(dict(token=token, row=index, recording=recording, slots=slots, case=case))
    groups = {k: v for k, v in groups.items() if v}
    ordered = sorted(groups, key=key)
    selected = [row for level in range(32) for rec in ordered for row in groups[rec][level:level+1]][:768]
    if len(selected) != 768:
        raise ValueError('Need the prespecified 768 real source scenes')
    keys = sorted({row['recording'] for row in selected}, key=lambda k: key('held:' + k))
    hold = set(keys[:max(1, len(keys)//4)])
    for row in selected:
        row['split'] = 'held-recordings' if row['recording'] in hold else 'fit-recordings'
    selected.sort(key=lambda row: (row['case']['log_name'], row['token']))
    write(roster, {'source': 'original NAVTRAIN', 'locked_utc': utc(), 'selection': 'native joint shortfall≤.02 per protocol, both≥.85, then exact returned tie preference, 4 candidates maximum',
                   'holdout': 'first 25 percent of recording IDs ordered by a fixed hash before labeling',
                   'inputs': {'pack': digest(PACK / 'complete.json'), 'definition': digest(DOC),
                              'actions': digest(SCALE / 'actions-complete.json'), 'native_binding': digest(BINDING)},
                   'rows': selected})


def assemble():
    roster = OUT / 'roster.json'
    manifest = read(roster)
    rows = manifest['rows']
    verify(SCALE / 'actions-complete.json', manifest['inputs']['actions'])
    verify(PACK / 'complete.json', manifest['inputs']['pack'])
    verify(BINDING, manifest['inputs']['native_binding'])
    compiled = {row['token']: (i, row) for i,row in enumerate(rows)}
    signed = read(SCALE / 'actions-complete.json')
    commands = np.full((len(rows), 4, 8, 3), np.nan, dtype=np.float32)
    dac = np.full((len(rows), 4), np.nan, dtype=np.float32)
    candidate_id = np.full((len(rows), 4), -1, dtype=np.int64)
    native_labels = np.full((len(rows), 4, 2), np.nan, dtype=np.float32)
    teacher = np.array(native_labels)
    source_latent = PACK / 'latent.npy'
    verify(source_latent, read(PACK / 'complete.json')['files']['latent.npy'])
    # Exact action part receipts are checked even though only sampled rows are copied.
    latents = np.load(source_latent, allow_pickle=False, mmap_mode='r')
    soft = np.load(PACK / 'soft-student.npy', allow_pickle=False, mmap_mode='r')
    hard = np.load(PACK / 'native-student.npy', allow_pickle=False, mmap_mode='r')
    latent = np.zeros((len(rows), 4, latents.shape[-1]), dtype=np.float32)
    target = np.load(SOURCE / 'gt.npy', allow_pickle=False, mmap_mode='r')
    truths = target[[row['row'] for row in rows]]
    part_receipts = {}
    for name, expected in signed['receipts_sha256'].items():
        part = SCALE / name
        proof = read(part / 'complete.json')
        verify(part / 'complete.json', expected)
        with np.load(part / 'actions.npz', allow_pickle=False) as db:
            matches = [(j, t) for j, t in enumerate(db['tokens'].astype(str).tolist()) if t in compiled]
            if not matches:
                continue
            wire = part / 'actions.npz'
            verify(wire, proof['actions_sha256'])
            native_doc = read(part / 'native-v2/complete.json')
            measurements = part / 'native-v2/metrics.npy'
            verify(measurements, native_doc['files_sha256']['metrics.npy'])
            if not np.array_equal(db['tokens'], np.load(part / 'native-v2/tokens.npy', allow_pickle=False)):
                raise ValueError('Native scores did not use these exact action rows')
            native_v2 = np.load(measurements, allow_pickle=False, mmap_mode='r')
            cols = {k: native_doc['metric_names'].index(k) for k in ('drivable_area_compliance','score_no_ec')}
            pose = db['poses']
            for j, token in matches:
                i, row = compiled.pop(token)
                ss = row['slots']
                if not np.array_equal(native_v2[j, ss, cols['score_no_ec']].astype(np.float32), hard[row['row'], ss, 1]):
                    raise ValueError('Packed native v2 and original PDM scores differ')
                u = len(ss)
                candidate_id[i, :u] = ss
                commands[i, :u] = pose[j, ss]
                dac[i, :u] = native_v2[j, ss, cols['drivable_area_compliance']]
                native_labels[i, :u] = hard[row['row'], ss]
                teacher[i, :u] = soft[row['row'], ss]
                latent[i, :u] = latents[row['row'], ss]
            part_receipts[name] = {'actions': proof['actions_sha256'], 'native_v2_metrics': native_doc['files_sha256']['metrics.npy']}
    if compiled or np.any((candidate_id >= 0).sum(axis=1) < 2):
        raise ValueError('Source labels lost some planned action rows')
    file = OUT / 'commands.npz'
    write_array(file, tokens=[r['token'] for r in rows], candidate_id=candidate_id, poses=commands,
                native_dac=dac, score=native_labels, soft=teacher, latent=latent, logged=truths)
    write(OUT / 'commands.json', {'roster': digest(roster), 'commands': digest(file), 'parts': part_receipts,
                                  'stored_g2_candidates': int((candidate_id >= 0).sum()), 'rows': len(rows)})


def init_engine():
    global _ENGINE
    for key_, child in (('TMPDIR','tmp'), ('XDG_CACHE_HOME','xdg'), ('NUMBA_CACHE_DIR','numba'), ('MPLCONFIGDIR','mpl')):
        path = OUT / 'cache' / child
        path.mkdir(exist_ok=True, parents=True)
        os.environ[key_] = str(path)
    sys.path.insert(0, str(PDM))
    from score import runtime, scoring
    runtime(2)
    os.environ['NAVSIM_EXP_ROOT'] = str(OUT / 'cache')

    import shapely
    from navsim.common.dataclasses import Trajectory
    from navsim.common.enums import SceneFrameType
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import coords_array_to_polygon_array, state_array_to_coords_array
    from nuplan.common.maps.abstract_map import SemanticMapLayer
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    sampling, simulator, scorer, _ = scoring(2)
    _ENGINE = dict(shape=shapely, plan=Trajectory, original=SceneFrameType.ORIGINAL, sampling=sampling,
                   input=TrajectorySampling(num_poses=8, interval_length=.5), sim=simulator, interp=get_trajectory_as_array,
                   transform=transform_trajectory, coords=state_array_to_coords_array, polygons=coords_array_to_polygon_array,
                   vehicle=scorer._vehicle_parameters, layers=[SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
                   SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA])


def signed(shape, roads, footprint):
    if shape.covers(roads, footprint):
        return float(shape.distance(roads.boundary, footprint))
    low, high = 0., .25
    while not shape.covers(shape.buffer(roads, high, quad_segs=48), footprint):
        high *= 2
        if high > 128.:
            raise ValueError('Unreliable distant road geometry')
    while high - low > .01:
        mid = (high+low)/2
        if shape.covers(shape.buffer(roads, mid, quad_segs=48), footprint):
            high = mid
        else:
            low = mid
    return -(high+low)/2


def geometry(item):
    row, plans, cached_dac = item
    env = _ENGINE
    shape = env['shape']
    cache_path = Path(row['case']['cache_v2'])
    raw = cache_path.read_bytes()
    cache = pickle.loads(lzma.decompress(raw))
    if cache.scene_type != env['original'] or cache.log_name != row['case']['log_name']:
        raise ValueError('Non-original or differently bound NAVTRAIN cache')
    drivable = cache.drivable_area_map
    idx = drivable.get_indices_of_map_type(env['layers'])
    polys = [drivable[drivable.tokens[i]] for i in idx]
    if not polys or any(not shape.is_valid(poly) for poly in polys):
        raise ValueError(f'Undefined native drivable boundary for {row["token"]}')
    union = shape.union_all(polys)
    if union.is_empty or union.geom_type not in ('Polygon','MultiPolygon') or not shape.is_valid(union):
        raise ValueError('Nonpolygonal or invalid road union')
    shape.prepare(union)
    now = cache.ego_state
    trajectories = [env['transform'](env['plan'](pose, env['input']), now) for pose in plans]
    reference = [env['interp'](cache.trajectory, env['sampling'], now.time_point)]
    desired = [env['interp'](t, env['sampling'], now.time_point) for t in trajectories]
    state = env['sim'].simulate_proposals(np.stack([*reference, *desired]), now)[1:]
    coordinates = env['coords'](state, env['vehicle'])
    footprints = env['polygons'](coordinates)
    ours = np.array([[signed(shape, union, foot) for foot in candidate] for candidate in footprints])
    if ours.shape != (len(plans), 41) or not np.allclose(ours[:,0], ours[0,0], atol=1e-10, rtol=0):
        raise ValueError('Wrong 10 Hz executed horizon or inconsistent initial ego')
    native_contains = drivable.points_in_polygons(coordinates)[:, :, :, :4][idx].any(axis=0).all(axis=(1,2))
    initial_corners = coordinates[:, :, :4]
    ours_corner = shape.covers(union, shape.points(initial_corners)).all(axis=(1,2))
    return {'token': row['token'], 'cache_sha256': hashlib.sha256(raw).hexdigest(), 'road_parts': len(polys),
            'union_area_m2': float(union.area), 'cache_dac': None if cached_dac is None else cached_dac.tolist(),
            'raw_native_corner_dac': native_contains.tolist(),
            'union_corner_dac': ours_corner.tolist(), 'future_clearance_m': ours[:, 1:].min(axis=1).tolist(),
            'initial_clearance_m': float(ours[0, 0]), 'full_10hz_signed_distance_m': ours.tolist(),
            'native_sim_execution_sha256': hashlib.sha256(state.tobytes()).hexdigest()}


def label(small, workers):
    file = OUT / 'commands.npz'
    verify(file, read(OUT / 'commands.json')['commands'])
    panel = read(OUT / 'roster.json')['rows']
    indices = np.linspace(0, len(panel)-1, 12, dtype=int).tolist() if small else list(range(len(panel)))
    with np.load(file, allow_pickle=False) as z:
        poses, labels, ids = z['poses'], z['native_dac'], z['candidate_id']
        pairs = [(panel[i], poses[i, ids[i]>=0], labels[i, ids[i]>=0]) for i in indices]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'), initializer=init_engine) as pool:
        results = list(pool.map(geometry, pairs, chunksize=3))
    path = OUT / ('smoke-labels.json' if small else 'labels.json')
    write(path, {'rows': results, 'source': digest(OUT / 'roster.json'), 'commands': digest(file), 'finished_utc': utc()})
    print(path, len(results), flush=True)


def analytical_checks():
    init_engine()
    import shapely
    from shapely import box

    left, right = box(-5., -4., 0., 4.), box(0., -4., 5., 4.)
    road = shapely.union_all([left, right])
    foot = box(-1., -1., 1., 1.)
    values = [signed(shapely, road, foot), signed(shapely, road, box(4., -1., 5.2, 1.)),
              signed(shapely, road.difference(box(-.3, -.3, .3, .3)), foot)]
    if not np.allclose(values, [3., -.2, -.3], atol=.011, rtol=0):
        raise ValueError(f'False internal seam or missed road hole: {values}')
    write(OUT / 'analytical-checks.json', {'inside_across_shared_seam_m': values[0], 'partial_outside_m': values[1],
          'interior_hole_full_footprint_m': values[2], 'expected_m': [3., -.2, -.3]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'assemble', 'smoke', 'full', 'analytical'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.action in ('smoke','full'):
        label(args.action == 'smoke', args.workers)
    else:
        {'plan': plan, 'assemble': assemble, 'analytical': analytical_checks}[args.action]()
