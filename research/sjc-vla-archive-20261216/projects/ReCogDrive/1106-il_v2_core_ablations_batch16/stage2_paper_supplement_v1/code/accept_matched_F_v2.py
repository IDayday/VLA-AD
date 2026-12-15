"""Scorer-only acceptance for actual inputs; independently rebuild selected EC."""
from pathlib import Path
import argparse
import json
import math
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
sys.path.insert(0, str(B16 / 'frozen/train_v1'))
from s201_actual_matching_v1 import read, ref, save
from b13_v2_policy_math import compose


def main():
    cfg_path = Path(__import__('sys').argv[1])
    cfg = read(cfg_path)
    baseline = read(B16 / 'resources/NEW_BASELINE.json')
    assert cfg['feedback'] == baseline['feedback']['path']
    assert cfg['seed'] in [20261026,20261027,20261028] and cfg['K'] == 32 and cfg['auxiliary_not_used']
    folder = ROOT / 'workflow/scorers' / cfg['name'] / 'formal'
    done = read(folder / 'COMPLETE.json')
    assert not done['engineering_only'] and done['no_historical_learned_init']
    init = read(folder / 'INITIALIZATION.json')
    assert init['views'] == 'current front only' and init['no_new_component_heads']
    assert init['updated'] == ['attention', 'heads']
    curves = [read(folder / f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)]
    selected = max(curves, key=lambda x: (x['ePDMS'], -x['epoch']))
    selection = read(folder / 'SELECTION.json')
    assert done['main_epoch'] == selection['epoch'] == selected['epoch']
    assert not selection['uses_TEST']
    for epoch in range(1, 5):
        d = read(folder / f'epoch{epoch}/COMPLETE.json')
        assert d['exposed'] == 85813 and d['distributed_world'] == 16
        assert d['all_rank_weights_equal'] and any(row['gradient'] > 0 for row in d['trace'])
        assert all(math.isfinite(row[key]) for row in d['trace'] for key in ['loss', 'gradient'])
    feedback = read(cfg['feedback'])
    terms = np.load(feedback['arrays']['terms'], mmap_mode='r')
    edges = np.load(feedback['arrays']['edge'], mmap_mode='r')
    previous = np.load(feedback['previous'])
    metadata = read(B16.parent / '1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    rows = {}
    outputs = {}
    for population in ['TRAIN', 'TUNE', 'TEST']:
        p = folder / f'epoch{selected["epoch"]}/evaluation' / population / 'COMPLETE.json'
        d = read(p); z = np.load(d['result']['path'])
        ids = np.asarray(metadata['indices'][population])
        assert np.array_equal(z['indices'], ids)
        assert z['scores'].shape == (len(ids), 33) and z['component_logits'].shape == (len(ids), 33, 6)
        assert np.isfinite(z['scores']).all() and np.isfinite(z['component_logits']).all()
        assert np.array_equal(z['choice'], z['scores'].argmax(1))
        lookup = {int(i): j for j, i in enumerate(ids)}
        prev = np.asarray([lookup.get(int(previous[i]), -1) for i in ids])
        truth = compose(terms[ids], edges[ids], prev, z['choice'])
        base = compose(terms[ids], edges[ids], prev, np.zeros(len(ids), np.int64))
        assert np.max(abs(truth - z['selected_per_noise'])) < 1e-10
        assert np.max(abs(base - z['Base_per_noise'])) < 1e-10
        assert abs(float(truth.mean()) - d['ePDMS']) < 1e-10
        assert abs(float((truth - base).mean()) - d['delta']) < 1e-10
        main_path = Path(baseline['scorer']['path']).parent / 'evaluation' / population / 'COMPLETE.json'
        main = read(main_path)
        assert abs(float(base.mean()) - main['Base_ePDMS']) < 1e-8
        rows[population] = dict(ePDMS=float(truth.mean()), Base_ePDMS=float(base.mean()),
                                delta_Base=float((truth-base).mean()),
                                delta_main=float(truth.mean()-main['ePDMS']), source=ref(p))
        outputs[population] = (ids, truth, np.load(main['result']['path'])['selected_per_noise'])
    ids, actual, original = outputs['TEST']
    difference = (actual-original).mean(1)
    sessions = np.asarray([metadata['rows'][int(i)]['session'] for i in ids])
    unique = np.unique(sessions)
    sums = np.asarray([difference[sessions == session].sum() for session in unique])
    counts = np.asarray([(sessions == session).sum() for session in unique])
    draws = np.random.default_rng(20261116).integers(0, len(unique), (5000, len(unique)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    save(ROOT / 'accepted' / (cfg['name'] + '.json'), dict(
        status='PASS_B16_S2_ACTUAL_MATCHED_F_FULL_POLICY', config=ref(cfg_path),
        population_metrics=rows, main_TEST_delta=float(difference.mean()),
        TEST_session_paired_95pct=np.quantile(boot, [.025, .975]).tolist(),
        seed=cfg['seed'], epoch=selected['epoch'], ordinary=True,
        same_frozen_K32_feedback=baseline['feedback'], Oracle_unchanged=True,
        candidate_input=cfg['candidate_input'], actual_original_G_input=cfg.get('candidate_kind')!='native_G_prefix3', native_G_prefix3=cfg.get('candidate_kind')=='native_G_prefix3', no_A_training_or_execution=True,
        candidate_fixed_S0_to_S4=True, complete_official_joint_policy_EC=True,
        no_TEST_selection=True, predeclared_S209_repeat=bool(cfg.get('S209_predeclared',False)),
    ))
    print('FIXED_PROTOCOL_MATCHED_F_ACCEPTED', rows, flush=True)


if __name__ == '__main__':
    main()
