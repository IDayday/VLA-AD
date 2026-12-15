"""Verify existing eval875 outputs and write a small receipt. No evaluator or simulator run."""
import hashlib
import json
import math
import statistics
from pathlib import Path

stage = Path(__file__).resolve().parents[1]
source = stage/'alpasim-handoff/complete-final'
hashes = {}
def read(name):
    data = (source/name).read_bytes()
    hashes[name] = hashlib.sha256(data).hexdigest()
    return json.loads(data)

plan = read('plan.json')
run = read('execution.json')
pairs = read('paired-scores.json')
logs = read('rollouts.json')
seed = 20261121
assert run['plan_sha256'] == hashes['plan.json']
assert plan['campaign']['navigation'] == 'recorded' and plan['candidates'] == 1
assert plan['seed'] == run['seed'] == pairs['seed'] == seed
assert plan['steps'] == run['steps'] == pairs['steps'] == 199
targets = {x['clip'] for x in plan['scenes'] if x['policy_start_us'] is None}
matched = {x['clip']:x['scores'] for x in pairs['pairs'] if x['policy_start_us'] is None}
assert targets == set(matched) == set(plan['campaign']['scenes'])
assert len(targets) == len(plan['scenes']) == len(pairs['pairs']) == run['expected_scenes'] == 875
index = {(x['model'],x['clip_id']):x['rollout_uuid'] for x in logs
         if x['seed']==seed and x['success'] and not x['error'] and x['policy_start_us']=='AUTO'}
assert len(logs)==len(index)==len(set(index.values()))==run['total_rollouts']==1750
models = {x['label']:x['checkpoint'] for x in plan['models']}
verified = {}
criteria = None
for label,prefix in [('plain',''),('coc','stage2')]:
    assert models[label] == str(stage.parent/prefix/'runs/train/checkpoint-5268')
    results = read(f'scores/{label}/results-summary.json')
    assert results['scene_score_enabled']
    if criteria is None:
        criteria = results['score_criteria']
    assert results['score_criteria'] == criteria
    stats, = results['metrics_results']
    rows = results['rollouts']
    assert len(rows) == stats['n_clips'] == 875 and stats['n_rollouts'] == 1
    assert {x['scene_key'] for x in rows} == {c+'@t0=AUTO' for c in targets}
    for x in rows:
        clip = x['scene_key'].split('@')[0]
        rec = matched[clip][label]
        assert x['run_name']==label and x['rollout_id']==f"{seed}__{rec['rollout_uuid']}"
        assert index[label,clip]==rec['rollout_uuid']
        assert x['score']==rec['scene_score'] and 0 <= x['score'] <= 1
        assert x['metrics']['offroad_or_collision_at_fault']==rec['at_fault']
        assert x['metrics']['dist_traveled_m']==rec['distance_m']
    score = statistics.mean(x['score'] for x in rows)
    incidents = sum(matched[c][label]['at_fault'] for c in targets)
    km = sum(matched[c][label]['distance_m'] for c in targets)/1000
    distance = stats['avg_dist_between_incidents_at_fault']
    assert math.isclose(km/incidents,distance,rel_tol=1e-10)
    summary = pairs['models'][label]
    assert summary['scenes']==summary['rollouts']==875 and summary['rollouts_without_distance_metrics']==0
    assert summary['rollouts_with_at_fault_incident']==incidents
    assert math.isclose(summary['Scene Score (0-1)'],score,rel_tol=1e-12)
    assert summary['At-fault Incident Distance (km)']==distance
    verified[label] = dict(checkpoint=models[label],scene_score=score,incident_distance_km=distance,
                           incident_rollouts=incidents,observed_km=km)
receipt = dict(status='PASS',seed=seed,epoch=4,pairs=len(targets),rollouts=len(index),models=verified,
               source=str(source.relative_to(stage)),sha256=hashes)
(stage/'records/alpasim-paired-20261121.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(verified)
