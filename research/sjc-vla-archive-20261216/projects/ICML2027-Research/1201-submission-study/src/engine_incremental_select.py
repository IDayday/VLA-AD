"""Freeze a 12-recording density sample from t0 only, using the native IDM builder."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from engine_nuplan import CACHE, MAP_ROOT, VEHICLE, NuPlanScenario, ReactiveWithLeader, agent_by_id, write_atomic


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--manifest', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
manifest_bytes = args.manifest.read_bytes()
input_data = json.loads(manifest_bytes)
records = []
for row in input_data['scenarios']:
    db = Path(row['db']).resolve(strict=True)
    # With extraction=None the devkit exposes exactly one LiDAR sample.
    scenario = NuPlanScenario(str(CACHE), str(db), row['token'], row['timestamp_us'], 'controlled_following',
                              str(MAP_ROOT), 'nuplan-maps-v1.0', row['city'], None, VEHICLE)
    assert scenario.get_number_of_iterations() == 1
    observed = scenario.initial_tracked_objects
    lead = agent_by_id(observed, row['leader'])
    if lead is None:
        raise ValueError(f'Missing selected t0 actor in {row["token"]}')
    ego = scenario.get_ego_state_at_iteration(0)
    initial = ReactiveWithLeader(scenario, row['leader'], [lead])._get_idm_agent_manager()
    count = len(initial.agents)
    in_range = sum(agent.to_se2().distance_to(ego.center) <= 100 for agent in initial.agents.values())
    tie = hashlib.sha256(f'incremental-density-v1/{row["recording"]}/{row["token"]}'.encode()).hexdigest()
    records.append({**row, 't0_native_idm_count': count, 't0_native_idm_radius_100m_count': in_range,
                    'density_tie_sha256': tie})
ordered = sorted(records, key=lambda row: (row['t0_native_idm_radius_100m_count'], row['density_tie_sha256']))
assert len(ordered) == 24 and len({row['recording'] for row in ordered}) == 24
middle = len(ordered) // 2
rank_bands = {'low': (0, 4), 'middle': (middle - 2, middle + 2), 'high': (len(ordered) - 4, len(ordered))}
selected = []
for regime, (start, stop) in rank_bands.items():
    for idx in range(start, stop):
        selected.append({**ordered[idx], 'density_rank': idx + 1, 'density_stratum': regime})
assert len(selected) == len({row['recording'] for row in selected}) == 12
write_atomic(args.output, dict(origin=str(args.manifest), manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                               density_definition='t0-native-IDM-map-snapped non-foreground agents within 100m of ego center',
                               visible_candidate_recordings=len(ordered), strata=dict(Counter(row['density_stratum'] for row in selected)),
                               input_audit=[dict(rank=i, token=row['token'], recording=row['recording'],
                                                 count=row['t0_native_idm_radius_100m_count'],
                                                 before_radius=row['t0_native_idm_count'], tie=row['density_tie_sha256'])
                                            for i, row in enumerate(ordered, 1)], scenarios=selected))
