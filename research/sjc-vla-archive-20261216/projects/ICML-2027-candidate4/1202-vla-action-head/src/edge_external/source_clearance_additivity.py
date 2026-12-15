"""Compare the source clearance signal with the currently deployable G2 scoring head."""

import numpy as np
import torch
from torch import nn

from gtrs_teacher_actor import RELEASE, module
from gtrs_teacher_source import digest, read, verify, write
from source_clearance_labels import OUT
from source_clearance_screen import recording_bootstrap


def main():
    torch.set_num_threads(4)
    source = OUT / 'screen-complete.json'
    proof = read(source)
    held_file = OUT / 'held-scene-action-pairs.json'
    verify(held_file, proof['held_pairs_sha256'])
    student_file = OUT / 'clearance-student.pt'
    verify(student_file, proof['trained_weights_sha256'])
    command_file = OUT / 'commands.npz'
    verify(command_file, read(OUT / 'commands.json')['commands'])
    model = module('source_bound_reference', RELEASE / 'predict.py').load_policy()
    prior = model.proposals.value
    state = torch.load(student_file, weights_only=True, map_location='cpu')
    with np.load(command_file, allow_pickle=False) as input_:
        x = torch.from_numpy(input_['latent'])
        row = {str(t): k for k,t in enumerate(input_['tokens'])}
        raw = input_['soft']
    student = nn.Sequential(nn.Linear(x.shape[-1], 32), nn.GELU(), nn.Linear(32, 1)).eval()
    student.load_state_dict(state['model'], strict=True)
    with torch.inference_mode():
        scores = prior(x).sigmoid().numpy()
        gap = student((x-state['mean'])/state['scale']).squeeze(-1).numpy()
    # Fixed before comparing the held recordings. This combines probabilities
    # with a bounded conditional margin and does not select a deployment rule.
    predictors = {'deployed_v2': scores[..., 1], 'deployed_joint': scores.mean(-1), 'source_teacher_joint': raw.mean(-1),
                  'learned_clearance': gap, 'deployed_joint_plus_clearance': scores.mean(-1)+.004*np.clip(gap, -1., 1.)}
    all_pairs = read(held_file)
    out = {}
    for name, pairs in (('all', all_pairs), ('same_native_scores_and_dac', [p for p in all_pairs if
                         p['same_real_binary_dac'] and p['exact_same_native_v1_v2']])):
        useful = [pair for pair in pairs if abs(pair['actual_gap_m']) >= .15]
        matches = {}
        for k, vals in predictors.items():
            raw = [vals[row[p['scene']], p['a']] - vals[row[p['scene']], p['b']] for p in useful]
            expected = np.sign([p['actual_gap_m'] for p in useful])
            matches[k] = np.where(np.abs(raw)>1e-8, (np.sign(raw)==expected).astype(float), .5)
        ids = [p['recording'] for p in useful]
        base = matches['deployed_joint']
        out[name] = {'pairs': len(useful), 'correct_order': {k:{'accuracy':float(a.mean()), **recording_bootstrap(a,ids),
             'paired_difference_vs_deployed_joint':{'mean':float((a-base).mean()), **recording_bootstrap(a-base,ids)}} for k,a in matches.items()}}
    sensitivity = {}
    for eps in (.008, .02):
        nearby = []
        for pair in all_pairs:
            if abs(pair['actual_gap_m']) < .15:
                continue
            i, a, b = row[pair['scene']], pair['a'], pair['b']
            score = scores[i,a] - scores[i,b]
            if np.max(np.abs(score)) <= eps:
                y = np.sign(pair['actual_gap_m'])
                nearby.append((pair['scene'], pair['recording'], float(np.sign(score.mean()) == y),
                               float(np.sign(gap[i,a]-gap[i,b]) == y)))
        data = np.asarray([r[2:] for r in nearby])
        sensitivity[str(eps)] = {'pairs':len(data), 'scenes':len({p[0] for p in nearby}),
            'rank_fraction': {'deployed_joint':float(data[:,0].mean()), 'learned_clearance':float(data[:,1].mean())},
            'clearance_student_vs_deployed_joint':recording_bootstrap(data[:,1]-data[:,0],[p[1] for p in nearby])}
    write(OUT / 'deployed-score-additivity.json', {'source_screen_sha256': digest(source), 'results': out,
          'fixed_additive_characterization':'native learned joint probability + .004 × clearance estimate clipped to [-1,1] m',
          'exploratory_predicted_score_ties': sensitivity,
          'meanings':'Pair ordering on held NAVTRAIN, before deployment and without NavSafe tuning'})


if __name__ == '__main__':
    main()
