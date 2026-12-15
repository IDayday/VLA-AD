"""Pair the two frozen policies across the two preregistered HUGSIM controllers."""
from pathlib import Path

import numpy as np

from features_data import TASK
from frozen_score_accounting import summarize
from qwen_isolated_final import read, sha, staged, store
from transfer_hugsim import episode_dir


def load(root):
    summary = read(root/'summary.json')
    protocol = read(root/'protocol.json')
    if summary['engineering'] or summary['complete_episodes'] != 872 or summary['paired_initial_states_verified'] != 436:
        raise ValueError('Expected 436 paired S0 episodes under each evaluation configuration')
    rows = {}
    for item in protocol['episodes']:
        result = read(episode_dir(root,item)/'accepted.json')
        key = (item['scenario_id'], item['arm'])
        if item != result['job'] or item['noise'] != 0 or key in rows:
            raise ValueError('Incorrect HUGSIM episode identity')
        rows[key] = result
    return rows, sha(root/'summary.json')


def main():
    population = {}
    signatures = {}
    controllers = ('strict_upstream', 'corrected_heading_v1')
    for controller in controllers:
        for arm in ('primary','control'):
            root = TASK/'runtime'/f'transfer_raw1536_final_{arm}_{controller}_s0'
            population[controller,arm], signatures[f'{controller}/{arm}'] = load(root)
    keys = set(population[controllers[0],'primary'])
    if any(set(rows) != keys for rows in population.values()) or len(keys) != 872:
        raise ValueError('Controller or policy changed the scene population')
    clusters, scores, scenarios = [], [], sorted({key[0] for key in keys})
    first = ('initial_rgb_sha256','initial_state_sha256','simulator_seed','first_policy_seed')
    for scene in scenarios:
        rows = [population[c,arm][scene,model] for c in controllers for arm,model in
                (('primary','learned'),('control','learned'),('primary','native-il'),('control','native-il'))]
        if any(len({r[k] for r in rows}) != 1 for k in first):
            raise ValueError(f'Initial evaluation signature differs across the eight runs at {scene}')
        cluster = {r['job']['reconstruction'] for r in rows}
        if len(cluster) != 1:
            raise ValueError('Different reconstruction for the same scenario')
        clusters.append(next(iter(cluster)))
        scores.append([r['official']['hdscore'] for r in rows])
    y = np.asarray(scores).reshape(436,2,4)
    if len(set(clusters)) != 81 or not np.isfinite(y).all():
        raise ValueError('Expected finite HD scores in all reconstructions')
    differences = {}
    for k, name in ((1,'control'),(2,'native'),(3,'repeat_native')):
        delta = y[:,:,0] - y[:,:,k]
        differences[f'primary_minus_{name}'] = {c:summarize(delta[:,i],clusters) for i,c in enumerate(controllers)}
        differences[f'primary_minus_{name}']['corrected_minus_strict'] = summarize(delta[:,1]-delta[:,0],clusters)
    result = {'status':'COMPLETE_MATCHED_S0_CONTROLLER_SENSITIVITY','scenes':436,
              'reconstructions':81,'complete_episodes':int(y.size),'summary_sha256':signatures,
              'controllers':list(controllers), 'arms':['primary','control','native','repeat_native'],
              'mean_hd':y.mean(0).tolist(),'paired':differences,'same_first_observation_all_eight':True}
    with staged(TASK/'results/hugsim-controller-sensitivity') as out:
        np.savez_compressed(out/'paired.npz',scenarios=np.asarray(scenarios),reconstruction=np.asarray(clusters),hd=y)
        result['paired_sha256'] = sha(out/'paired.npz')
        store(out/'complete.json',result)


if __name__ == '__main__':
    main()
