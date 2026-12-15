"""Compare the first controlled plans on identical observations in completed NavSafe rollouts."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[2]
ROOT = TASK / 'runtime/edge-external/navsafe'
OUTPUT = TASK / 'results/evening-scorecard/closed-deployment'
JOINT = 'proposal-ensemble-se2-mean'
SINGLE = 'bc-mean-joint-a33'
STANDARD = ('paired-gate-v1', *(f'balanced-shard-{i:02}-v1' for i in range(4)))
CONTROLS = {
    JOINT: (ROOT/'ensemble-final-b', STANDARD),
    SINGLE: (ROOT/'bc-final-b', STANDARD),
    'winner': (ROOT, ('paired-gate-v1', *(f'paired-interleave-{i:02}-v3' for i in range(4)))),
    'expert': (ROOT, ('expert-matched-gate-v1', *(f'expert-matched-balanced-{i:02}-v1' for i in range(4)))),
}
QUANTITIES = ('plan_4s_arc_m', 'plan_first_05s_m', 'controller_first_05s_m')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inspect(receipt):
    event = json.loads(receipt.read_bytes())
    case, arm = receipt.parent.parent.name, receipt.parent.name
    assert (event['state'], event['token'], event['arm']) == ('SCORED', case, arm)
    folder = receipt.parent / Path(event['run']).name
    body = (folder/'plan_records.json').read_bytes()
    assert sha(body) == event['observed']['plan_sha256']
    plan = json.loads(body)
    assert (plan['handoff_frame'], plan['sim_dt'], plan['replan_rate']) == (8, .1, 5)
    prediction = next(x for x in plan['predictions'] if not x['is_warmup'])
    assert prediction['frame'] == 8
    local = np.asarray(prediction['selected_ego'], float)
    assert local.shape == (8, 2) and np.isfinite(local).all()
    steps = np.linalg.norm(np.diff(local, axis=0, prepend=[[0.,0.]]), axis=1)
    executed = [x for x in plan['executed'] if 8 <= x['frame'] <= 12]
    assert [x['frame'] for x in executed] == list(range(8, 8+len(executed))) and len(executed)>0
    pre_control = np.asarray(prediction['ego_position'][:2])
    positions = np.array([x['position'][:2] for x in executed])
    distance = np.linalg.norm(np.diff(positions, axis=0, prepend=pre_control[None, :]), axis=1).sum()
    identity = [{'frame':r['frame'], 'observation':{k:v for k,v in r.items() if k!='frame'}}
                for r in event['observed']['first']]
    assert [r['frame'] for r in identity] == [0,5,8]
    state = tuple(pre_control) + (prediction['ego_heading'],)
    return case, arm, {
        'signature':sha(json.dumps([identity,state],sort_keys=True).encode()),
        'terminal_before_05s':len(executed)<5,
        'plan_4s_arc_m':float(steps.sum()), 'plan_first_05s_m':float(steps[0]),
        'controller_first_05s_m':float(distance), 'DS':event['score'],
        'plan_sha256':event['observed']['plan_sha256'],
    }


def main():
    pair = ROOT/'ensemble-final-b/matched-full-with-single'
    native = json.loads((pair/'complete.json').read_bytes())
    csv_body = (pair/'paired-scenes.csv').read_bytes()
    assert native['scenes']==native['scored']==280 and sha(csv_body)==native['csv']
    accepted = {r['case']:r for r in csv.DictReader(csv_body.decode().splitlines())}
    source = json.loads((ROOT/'freeze.json').read_bytes())
    membership = {r['token']:r['source_recording'] for r in source['rows']}
    cases = sorted(accepted)
    assert set(cases)==set(membership) and len(cases)==280
    paths = [p for arm,(root,batches) in CONTROLS.items() for batch in batches
             for p in sorted((root/batch/'episodes').glob('*/'+arm+'/accepted.json'))]
    assert len(paths)==280*len(CONTROLS)
    all_rows={arm:{} for arm in CONTROLS}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene,arm,row in pool.map(inspect,paths):
            assert scene not in all_rows[arm] and row['DS']==float(accepted[scene][arm])
            all_rows[arm][scene]=row
    assert all(set(rows)==set(cases) for rows in all_rows.values())
    assert all(len({rows[c]['signature'] for rows in all_rows.values()})==1 for c in cases)
    names, group, count = np.unique([membership[c] for c in cases],return_inverse=True,return_counts=True)
    assert len(names)==43
    draws=np.random.default_rng(271762).multinomial(43,np.full(43,1/43),size=10000)
    def effect(values):
        replicas=(draws@np.bincount(group,weights=values))/(draws@count)
        return {'difference':float(values.mean()),'recording_ci95':np.quantile(replicas,[.025,.975]).tolist()}
    results={}
    for arm,rows in all_rows.items():
        if arm==JOINT:
            continue
        metrics={}
        for key in QUANTITIES:
            left=np.asarray([all_rows[JOINT][c][key] for c in cases])
            right=np.asarray([rows[c][key] for c in cases])
            metrics[key]={'joint':float(left.mean()),'control':float(right.mean()),**effect(left-right)}
        results[arm]=metrics
    output = OUTPUT/'navsafe-handoff-plans.csv'
    with output.open('w',newline='') as stream:
        fields=['token','recording','arm',*next(iter(all_rows[JOINT].values())).keys()]
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for c in cases:
            for arm,rows in all_rows.items():
                writer.writerow({'token':c,'recording':membership[c],'arm':arm,**rows[c]})
    result={'scope':'Post hoc measurement of the first active control period, before the next replan. All runs have the same three visual observations and physical handoff pose. Distance after early termination is zero. The later episode score also depends on subsequent decisions and traffic.',
            'scenes':280,'recordings':43,'seed':271762,'bootstrap_draws':10000,
            'official_score_pair_sha256':sha((pair/'complete.json').read_bytes()),
            'per_scene_csv_sha256':sha(output.read_bytes()),
            'earlier_than_half_second_termination':{arm:sum(x['terminal_before_05s'] for x in rows.values()) for arm,rows in all_rows.items()},
            'joint_minus_reference':results}
    (OUTPUT/'navsafe-handoff-plans.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(results))
if __name__=='__main__':
    main()
