"""Audit the prescribed novel world geometry without reading any score."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import shapely
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from engine_nuplan import Window, WORLDS, agent_by_id, lead_worlds, write_atomic, xyh


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--manifests', type=Path, nargs='+', required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
results = []
for manifest in args.manifests:
    packet = json.loads(manifest.read_text())
    for record in packet['scenarios']:
        duration = 4.0 if 'camera' in manifest.name else 6.0
        scenario = Window(record, duration)
        scripts = lead_worlds(scenario, record, WORLDS)
        logged = []
        for frame in scenario.detections:
            actor = agent_by_id(frame, record['leader'])
            if actor is None:
                break
            logged.append(actor.center)
        logged_distance = float(np.linalg.norm(np.diff(xyh(logged)[:, :2], axis=0), axis=1).sum())
        layer = scenario.map_api._get_vector_map_layer(SemanticMapLayer.DRIVABLE_AREA)
        running = {}
        for name, actors in scripts.items():
            xyz = xyh([actor.center for actor in actors])
            points = shapely.points(xyz[:, :2])
            coverage = set(layer.geometry.sindex.query(points, predicate='within')[0].tolist())
            extent = float(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1).sum())
            running[name] = dict(steps=len(xyz), center_offroad_steps=[t for t in range(len(xyz)) if t not in coverage],
                                 logged_distance_m=logged_distance, script_distance_m=extent,
                                 approximate_tangent_extension_m=max(0.0, extent-logged_distance))
        results.append(dict(token=record['token'], source=str(manifest), cases=running))
counts = Counter()
for scenario in results:
    counts['windows'] += 1
    for world in scenario['cases'].values():
        counts['worlds'] += 1
        counts['worlds_with_some_offroad_center'] += bool(world['center_offroad_steps'])
        counts['worlds_with_tangent_extension'] += world['approximate_tangent_extension_m'] > .03
write_atomic(args.output, dict(cases=results, counts=dict(counts)))
