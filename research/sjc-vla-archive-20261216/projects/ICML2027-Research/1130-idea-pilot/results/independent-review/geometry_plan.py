"""Choose every black-box request using only frozen controls and privileged geometry."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np


OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
SIG_FORMAT = 'privileged-F-one-background-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def axes(yaw):
    heading = np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)
    lateral = np.stack((-np.sin(yaw), np.cos(yaw)), axis=-1)
    return np.stack((heading, lateral), axis=-2)


def sat_margin(paths, speed, geometry):
    # Full open-loop horizon, including the common initial time. The ego scoring
    # rectangle is 3.0 by 1.6 m. Foreground is the named scripted actor only.
    t = np.arange(17) * 0.25
    ego_axes = axes(paths[:, :, 2])
    other_axes = axes(np.asarray(geometry['yaw_deviation_rad']))
    corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    ego = np.einsum('ki,atij->atkj', corners * [1.5, .8], ego_axes)
    ego += paths[:, :, None, :2]
    other_shape = corners * [geometry['length_m'] / 2, geometry['width_m'] / 2]
    other_centers = (np.array([geometry['gap_m'], geometry['lateral_deviation_m']])
                     + (t * speed)[:, None] * other_axes[0])
    other = (other_shape @ other_axes)[None, :, :] + other_centers[:, None, :]
    normals = np.concatenate((ego_axes, np.broadcast_to(other_axes, ego_axes.shape)), axis=2)
    ego_proj = np.einsum('atkj,atij->atki', ego, normals)
    other_proj = np.einsum('tkj,atij->atki', other, normals)
    separating = np.maximum(ego_proj.min(axis=2) - other_proj.max(axis=2),
                            other_proj.min(axis=2) - ego_proj.max(axis=2))
    return separating.max(axis=2).min(axis=1)


def plan(menu):
    shared = menu != 'confirm8'
    folder = RESULTS / ('world-bit-transport' if shared else 'world-bit-confirm')
    binding = folder / 'binding.json'
    preflight = folder / 'cpu-preflight.json'
    geometry_file = RESULTS / 'motion-label-transport/blind54/true-geometry-audit.json'
    defaults = json.loads(binding.read_text())
    prep = json.loads(preflight.read_text())
    gates = {r['id']: r for r in prep['rows' if shared else 'inputs']}
    geometry = {r['id']: r for r in json.loads(geometry_file.read_text())['rows']}
    rows, elapsed = [], 0.0
    for entry in defaults['sample']:
        key = entry['id']
        source = folder / 'inputs' / (key + '.npz')
        assert sha(source) == entry['numeric_inputs_sha256' if shared else 'input_sha256']
        with np.load(source) as arrays:
            if shared:
                which = entry['dedup'][menu]['canonical']
                assert gates[key]['menus'][menu]['routes_excluded_from_inference'] == 0
            else:
                which = list(range(entry['unique_controls']))
                assert gates[key]['eligible_count'] == len(which)
            names = arrays['names'][which].tolist()
            paths = arrays['local_xy_yaw'][which]
            speeds = arrays['speed']
        assert paths.shape == (len(names), 17, 3) and np.asarray(speeds).shape == (2,)
        tick = perf_counter()
        margins = np.stack([sat_margin(paths, v, geometry[key]) for v in speeds])
        foreground = margins <= 0
        # The query schedule is fixed before reading even the first native outcome.
        requests = [next((w for w in (0, 1) if not foreground[w, a]), None)
                    for a in range(len(names))]
        elapsed += perf_counter() - tick
        rows.append(dict(id=key, group=entry['group'], actions=names,
                         input_sha256=sha(source), query_world_per_action=requests,
                         foreground=foreground.tolist(),
                         min_abs_trajectory_margin_m=float(np.abs(margins).min())))
    inputs = {str(p.relative_to(RESULTS)): sha(p) for p in (binding, preflight, geometry_file)}
    plan = dict(schema=SIG_FORMAT, menu=menu, code_sha256=sha(Path(__file__)),
                inputs=inputs, world_order=defaults['worlds'], rows=rows)
    data = json.dumps(plan, indent=2, ensure_ascii=False) + '\n'
    dest = OUT / (menu + '-geometry-plan.json')
    if dest.exists():
        assert dest.read_text() == data
    else:
        with dest.open('x') as out:
            out.write(data)
    measure = dict(scope='CPU vertex SAT and query choice; arrays/geometry already loaded. No native timing.',
                   seconds=elapsed, plan_sha256=sha(dest), cases=len(rows),
                   distinct_actions=sum(len(r['actions']) for r in rows))
    timing = OUT / (menu + '-geometry-timing.json')
    if not timing.exists():
        with timing.open('x') as out:
            json.dump(measure, out, indent=2)
    print(menu, sum(w is not None for r in rows for w in r['query_world_per_action']), sha(dest))


if __name__ == '__main__':
    for name in sys.argv[1:]:
        if name not in ('qwen5', 'mixed26', 'confirm8'):
            raise ValueError(name)
        plan(name)
