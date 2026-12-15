"""Freeze the paired sensor and geometry controls before independent confirmation."""
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np

from pack_labels import atomic_json

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / 'evidence/native/tune-panels/confirmation.json'
STUDY = ROOT / 'runs/backbone-a-v1'
NATIVE = ROOT / 'evidence/native/backbone-a-v1'
SEEDS = (1202, 1203, 1204)


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def freeze(destination):
    scores = [read(NATIVE / v / 'summary.json')['policies'] for v in ('v1.1','v2.2')]
    manifest = {p['name']:p for p in read(STUDY / 'policies.json')['policies']}
    decisions, policies = [], []
    for sensor in ('front','multi'):
        for family in ('nominal-topk','executed-topk'):
            options = []
            for k in (16,64):
                names = [f'{sensor}--{family}-s{s}--direct-k{k}' for s in SEEDS]
                means = 100*np.array([[v[name]['score'] for v in scores] for name in names]).mean(0)
                options.append((min(means-[93.,90.7]),sum(means),-k,means))
            _,_,neg_k,means = max(options,key=lambda o:o[:3])
            k = -neg_k
            decisions.append({'sensor':sensor,'family':family,'K':k,'mean_dev_v1_v2':means.tolist()})
            ensemble = read(STUDY / 'actions' / sensor / f'{family}-ensemble' / f'direct-k{k}-spec.json')
            for name,members in [('ensemble',ensemble['members']),*[(f's{s}',[m]) for s,m in zip(SEEDS,ensemble['members'],strict=True)]]:
                policy_name = f'{sensor}--{family}-{name}--direct-k{k}'
                reference = manifest[policy_name]
                policies.append(ensemble|{'name':policy_name,'members':members,'sensor':sensor,
                    'dev_prediction':reference['path'],'dev_sha256':digest(reference['path'])})
    if len(policies)!=16 or len(read(PANEL)['tokens'])!=15859:
        raise ValueError('Wrong study population or number of policies')
    paths=[PANEL,ROOT/'evidence/native/tune-panels/dev.json',STUDY/'epochs.json',
           *[NATIVE/version/'summary.json' for version in ('v1.1','v2.2')],
           *[ROOT/'src'/p for p in ('panel_inference.py','deploy_policy.py','action_head.py',
                                    'tracking_geometry.py','confirmation_contract.py','eval_run.py','native/score.py','native/score_many.py')]]
    for sensor,folder in (('front','corpus-v1'),('multi','multiview-corpus')):
        paths.extend(ROOT/'cache'/folder/split/'complete.json' for split in ('TRAIN','TUNE','TEST','NAVHARD'))
    common={'purpose':'paired conventional performance controls, chosen exclusively on the 1577 development rows',
            'evaluations':{'confirmation':'15859 TUNE rows, 26 held-out source recordings','official_target_scores_opened':False},
            'rule':'each input and geometry family maximizes min(mean_seed_PDMS-93, mean_seed_ePDMS-90.7); then sum and smaller K',
            'fusion':'common-shortlist three-seed utility averaging; all individual heads also retained',
            'batch':32,'selection':decisions,'source_sha256':{str(p):digest(p) for p in paths},
            'policies':policies}
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if read(destination)!=common:raise ValueError('The existing contract differs')
    else:
        atomic_json(destination,common)
    print(digest(destination), decisions)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    freeze(p.parse_args().out)
