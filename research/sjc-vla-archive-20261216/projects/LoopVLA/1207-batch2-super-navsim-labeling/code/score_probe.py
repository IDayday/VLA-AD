"""Score the fixed Super probe with the same NAVSIM devkits as prior runs."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCATION = ROOT / 'work/dsw-plan-score'
SCORER = ROOT.parents[1] / 'Alpamayo/1121-first-baselines/code/navsim_r2'


def run(version):
    import pandas as pd
    sys.path.insert(0, str(SCORER))
    from score import runtime, scoring, score_case
    from aggregate import official_v2
    from contract import write

    runtime(version)
    os.environ['NAVSIM_EXP_ROOT'] = str(LOCATION)
    settings = scoring(version)
    cases = json.loads((LOCATION / 'cohort.json').read_text())
    rows = []
    for case in cases:
        prediction = json.loads((LOCATION / 'predictions' / f"{case['token']}.json").read_text())
        rows.extend(score_case(version, case, prediction, settings))
    scores = pd.DataFrame(rows)
    expected = {case['token'] for case in cases}
    if set(scores.token) != expected or len(scores) != len(expected) or scores.seed.nunique() != 1:
        raise ValueError('The fixed score cohort is incomplete')
    anchor_pairs = {case['token']: case['previous_token'] for case in cases if case['role'] == 'anchor'}
    if version == 2:
        from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
        if infer_start_adjacent_mapping(scores) != anchor_pairs:
            raise ValueError('The promised temporal pairs differ from the official mapping')
        scores, _ = official_v2(scores)
        valid_neighbors = set(scores.loc[scores.two_frame_extended_comfort.notna(), 'token'])
        if valid_neighbors != set(anchor_pairs):
            raise ValueError('Two-frame comfort is incomplete for anchor scenes')
    dest = LOCATION / f'v{version}-per-scene.csv'
    scores.drop(columns=['ego_simulated_states', 'weighted_metrics', 'weighted_metrics_array', 'weighted_metrics_weights'],
                errors='ignore').to_csv(dest, index=False)
    anchors = scores[scores.token.isin(anchor_pairs)]
    receipt = {'status': 'PASS', 'protocol': 'PDMS' if version == 1 else 'ePDMS',
               'version': 'v1.1' if version == 1 else 'v2.2', 'split': 'NAVTEST',
               'seed': int(scores.seed.iloc[0]), 'predicted': len(scores), 'anchors': len(anchors),
               'anchor_score': float(anchors.score.mean() * 100),
               'all_scene_score': float(scores.score.mean() * 100),
               'scene_csv': str(dest), 'pairs': anchor_pairs}
    write(LOCATION / f'v{version}-accepted.json', receipt)
    print(receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('version', type=int, choices=(1, 2))
    run(parser.parse_args().version)
