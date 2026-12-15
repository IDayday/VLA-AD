"""Verify paired training exposure and score frozen low-identity treatments on complete development logs."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from paired_scores import clustered, per_scene
from score_pack import digest
from train_direct import dump


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    root = Path("runs/tail-confirm")
    config = Path("config/tail-confirm.json")
    design = read(config)
    roster = {}
    batches = {}
    for trial in design['trials']:
        name, seed = trial['name'].rsplit('-s', 1)
        work = root / trial['name']
        result = read(work/'complete.json')
        extra = read(work/'tail-exposure.json')
        if (result['status'] != 'complete' or result['steps'] != 7200 or result['config'] != design['common']|trial
                or result['source_sha256']['tail_orbit.py'] != design['common']['tail_source_sha256']
                or extra['final_sha256'] != digest(work/'weights.pt') or extra['initial_sha256'] != digest(Path(trial['init']))
                or extra['scene_exposures'] != 576000):
            raise ValueError(f"Failed training audit for {trial['name']}")
        roster.setdefault(name, {})[int(seed)] = trial['name']
        batches.setdefault(seed, set()).add((extra['initial_sha256'], extra['observed_scene_and_action_sha256'],
                                              extra['unpermuted_teacher_ids_sha256'], result['first_exposure_sha256']))
    if len(roster) != 10 or any(set(items) != {1,2,3} for items in roster.values()) or any(len(group) != 1 for group in batches.values()):
        raise ValueError("Missing arm or unequal training input")
    audit = {'status':'complete','training_recipe_sha256':digest(config),'trials':30,'seeds':3,
             'same_source_data_actions_and_unpermuted_teacher':{seed:list(next(iter(group))) for seed,group in batches.items()}}
    dump(root/'exposure-verified.json', audit)
    if args.training_only:
        return
    dest = Path('results/tail-confirm-tune')
    corpus = Path('runtime/corpus-raw/TUNE')
    mapping = dict(zip(np.load(corpus/'token.npy'),np.load(corpus/'session.npy'),strict=True))
    ids = sorted(mapping)
    sessions = np.array([mapping[k] for k in ids])
    report = {'training':audit,'protocols':{},'primary_contrast':'rank_orbit', 'units':'absolute native score points (0–100)'}
    if len(ids)!=17475 or len(set(sessions))!=32:
        raise ValueError('Unexpected complete development cohort')
    for protocol in ('v1','v2'):
        folder = dest/protocol
        proof = read(folder/'complete.json')
        if (proof['status'],proof['split'],proof['protocol'],proof['scenes'],len(proof['models']))!=('complete','TUNE',protocol,17475,30):
            raise ValueError('Missing complete native policy evaluation')
        matrix = {}
        scores = {}
        for mode, by_seed in roster.items():
            data=[]
            for _, name in sorted(by_seed.items()):
                path=folder/name/'per-scene.csv.gz'
                if digest(path)!=proof['models'][name]['files_sha256'][path.name]:
                    raise ValueError(f'Changed scores for {name}')
                y=per_scene(path)
                if set(y)!=set(ids):
                    raise ValueError(f'Unpaired held-out recordings for {name}')
                vec=np.array([100*y[k] for k in ids])
                if not math.isclose(vec.mean(),proof['models'][name]['value'],abs_tol=1e-6):
                    raise ValueError('Official scalar does not match sample-level outcomes')
                data.append(vec)
            matrix[mode]=np.stack(data)
            scores[mode]={'seed_points':matrix[mode].mean(1).tolist(),'mean_points':float(matrix[mode].mean())}
        comparisons={}
        for a in ['rank_orbit','rank_sample','rank_true','orbit_scale']:
            comparisons[a]={}
            for b in matrix:
                if a==b:continue
                delta=matrix[a]-matrix[b]
                comparisons[a][b]=dict(**clustered(delta.mean(0),sessions),paired_seed_deltas=delta.mean(1).tolist())
        report['protocols'][protocol]={'official_sha256':digest(folder/'complete.json'),'scores':scores,'paired':comparisons}
    checks={}
    for name in ('rank_true','rank_mean','single'):
        v2=report['protocols']['v2']['paired']['rank_orbit'][name]
        v1=report['protocols']['v1']['paired']['rank_orbit'][name]
        checks[name]=v2['mean_points']>=.20 and v2['ci95_session_points'][0]>0 and v1['mean_points']>=-.20
    report['registered_substantive_gain']={'all_conditions_met':all(checks.values()),'by_control':checks,
        'contract_sha256':digest(Path('research/tail-orbit-contract.md'))}
    dump(dest/'paired.json',report)
    print(json.dumps(report['registered_substantive_gain']),flush=True)


if __name__=='__main__':
    main()
