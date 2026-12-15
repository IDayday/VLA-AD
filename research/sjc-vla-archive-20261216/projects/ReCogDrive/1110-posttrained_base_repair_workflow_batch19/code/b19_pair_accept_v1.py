"""Independent acceptance of immutable GT outputs; no optimization rerun."""
from b19_common import *
import argparse, math

def check_case(folder, branch, steps):
    r = read(folder / 'COMPLETE.json')
    model = read(r['model']['path'])
    assert model == read(branch_root(branch) / 'base/COMPLETE.json')
    assert len(r['caps']) == 3
    errors = []
    for cap in r['caps']:
        assert ref(cap['path']) == cap
        c = read(cap['path'])
        assert c['steps'] == steps and len(c['gradients']) == steps
        assert all(math.isfinite(v) and v >= 0 for v in c['gradients'])
        assert c['base_native_error'] < 2e-4
        assert ref(c['selected_artifact']['path']) == c['selected_artifact']
        errors.append(c['base_native_error'])
    t = read(folder / 'TRANSFER.json')
    assert t['S0_selection_unchanged'] and len(t['scores']) == 5
    best = read(r['best']['path'])
    assert abs(t['scores'][0]['selection_objective'] - best['selected']['selection_objective']) < 1e-9
    assert r['high_quality_S0'] == (best['selected']['conditional_ePDMS'] > 90 and best['selected']['population_marginal_scaled'] > 0)
    return dict(token=r['token'], qualified=r['high_quality_S0'], max_native_error=max(errors), result=ref(folder/'COMPLETE.json'))

def main(a):
    root = branch_root(a.branch)
    if a.action == 'real16':
        rows = []
        for rank in range(16):
            p = root / f'pairs/workers/{a.phase}/real16/rank{rank:03d}/COMPLETE.json'
            d = read(p)
            assert d['engineering_only'] and d['steps'] == 4 and d['scenes'] == 1
            assert d['frozen_parameters_verified'] and d['world'] == 16 and d['rank'] == rank
            assert read(d['model']['path']) == read(root/'base/COMPLETE.json')
            rows.append(check_case(Path(d['rows'][0]['result']['path']).parent, a.branch, 4))
        save(root/f'acceptance/REAL16_{a.phase}_V1.json', dict(status='PASS_B19_GT_REAL16_UPDATED_BASE',
             branch=a.branch,phase=a.phase,rows=rows,actual16=True,steps_per_cap=4,
             actual_original_G_and_v2_scores=True,own_neighbors=True,not_formal_pairing=True,
             acceptance_fix='base_native_error is stored per cap, not per case; optimization outputs unchanged'))
    else:
        manifest_path=root/('pairs/CASES.json' if a.phase=='initial' else 'pairs/A64/CASES.json')
        cases=read(manifest_path)['cases']; rows=[]
        for case in cases:
            folder=root/('pairs/cases' if a.phase=='initial' else 'pairs/A64/cases')/case['token']
            rows.append(check_case(folder,a.branch,24 if a.phase=='initial' else 40))
        status='PASS_B19_FULL_'+a.phase.upper()+'_GT'
        save(root/f'pairs/FULL_{a.phase.upper()}_ACCEPTANCE_V1.json',dict(status=status,branch=a.branch,
             scenes=len(cases),qualified=sum(r['qualified'] for r in rows),rows=rows,manifest=ref(manifest_path)))
        if a.phase=='initial':
            qualified={r['token'] for r in rows if r['qualified']}
            pending=[c for c in cases if c['token'] not in qualified]
            save(root/'pairs/A64/CASES.json',dict(status='FROZEN_B19_A64_ONLY_UNQUALIFIED',branch=a.branch,
                 cases=pending,scenes=len(pending),initial_acceptance=ref(root/'pairs/FULL_INITIAL_ACCEPTANCE_V1.json')))
    print('B19_INDEPENDENT_PAIR_ACCEPTED',a.branch,a.action,a.phase,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['real16','full'])
    p.add_argument('--branch',required=True,choices=BRANCHES);p.add_argument('--phase',default='initial',choices=['initial','A64'])
    main(p.parse_args())
