"""Later registered, all-seed confirmation of the eight first-backbone objectives."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from features_data import TASK
from features_pack import sha
from qwen_final_evaluation import world_binding
from qwen_final_report import hard_units, load_rows, stat_unit
from qwen_final_score import check_output, evaluate_exact
from qwen_isolated_final import read, staged, store
import score_navsim


ROOT = TASK/'runtime/first-objective-confirmation'
FREEZE = ROOT/'freeze'
CONTRACT = TASK/'research/first-backbone-objective-confirmation.md'
TRAIN = TASK/'runs/level-confirm'
CONFIG = TASK/'config/level-confirm.json'
ORIGINAL = TASK/'weights/frozen-primary-v1'
ARMS = ('rank-levels','single-level','hard-regression','levels','levels-strength2','structured','all-high','soft-reward')
ORIGINAL_NAMES = {'rank-levels':'primary','single-level':'matched-control'}
SOURCE = ('first_objective_confirmation.py','infer_policies.py','continuous.py','direct_actor.py',
          'qwen_final_score.py','qwen_final_report.py','score_policies.py','score_navsim.py')


def freeze():
    trials = read(CONFIG)['trials']
    expected = {f'{arm}-s{s}' for arm in ARMS for s in (1,2,3)}
    original = {m['name']:m for m in read(ORIGINAL/'models.json')}
    if {t['name'] for t in trials} != expected or len(trials) != 24:
        raise ValueError('The full original objective confirmation must be retained')
    rows, common = [], {}
    for trial in trials:
        name = trial['name']
        arm,seed = name.rsplit('-s',1)
        root = TRAIN/name
        receipt = read(root/'complete.json')
        weights = root/'weights.pt'
        state = sha(weights)
        if (receipt['status'] != 'complete' or receipt['steps'] != 7200
                or receipt['config']['name'] != name or receipt['config']['objective'] != trial['objective']
                or receipt['config']['init'] != trial['init']):
            raise ValueError(f'Original training budget or initialization changed for {name}')
        shared = (sha(TASK/trial['init']),receipt['first_exposure_sha256'],receipt['scene_exposures'])
        if common.setdefault(seed,shared) != shared:
            raise ValueError(f'Unmatched initialization or exposure at seed {seed}')
        alias = f'{ORIGINAL_NAMES[arm]}-s{seed}' if arm in ORIGINAL_NAMES else None
        if alias is not None and original[alias]['sha256'] != state:
            raise ValueError('The six original frozen heads have changed')
        rows.append({'name':name,'arm':arm,'seed':int(seed),'checkpoint':str(weights),'sha256':state,
                     'training_receipt_sha256':sha(root/'complete.json'),'original_alias':alias})
    with staged(FREEZE) as temp:
        store(temp/'models.json',rows)
        store(temp/'complete.json',{'status':'ALL_24_CHECKPOINTS_SEALED','contract_sha256':sha(CONTRACT),
              'config_sha256':sha(CONFIG),'original_freeze_sha256':sha(ORIGINAL/'selection.json'),
              'all_development_scores_sha256':sha(TASK/'results/level-confirm-tune/summary.json'),
              'source_sha256':{n:sha(TASK/'src'/n) for n in SOURCE},'models_sha256':sha(temp/'models.json'),
              'first_exposures_and_initialization':common})


def models():
    frozen = read(FREEZE/'complete.json')
    if (sha(CONTRACT) != frozen['contract_sha256'] or sha(FREEZE/'models.json') != frozen['models_sha256']
            or frozen['source_sha256'] != {n:sha(TASK/'src'/n) for n in SOURCE}):
        raise ValueError('The supplementary test contract or execution source has changed')
    roster = read(FREEZE/'models.json')
    if any(sha(Path(m['checkpoint'])) != m['sha256'] for m in roster):
        raise ValueError('A first-backbone test weight changed after the seal')
    return roster


def infer(split):
    roster = models()
    corpus = TASK/'runtime'/('corpus-lossless' if split=='NAVHARD' else 'corpus-raw')
    tokens = np.load(corpus/split/'token.npy',allow_pickle=False)
    cohort = world_binding(split)
    if len(cohort)!=len(tokens) or set(tokens)!=set(cohort) or (split=='NAVHARD' and sum(map(lambda t:len(t)==17,tokens))!=5462):
        raise ValueError('Source observation arrays use incomplete original identities')
    dest = ROOT/'inference'/split
    with staged(dest) as temp:
        output=temp/'predictions'
        subprocess.run([sys.executable,'-u','-B',str(TASK/'src/infer_policies.py'),'--mode','launch','--corpus',str(corpus),
                        '--split',split,'--models',str(FREEZE/'models.json'),'--out',str(output),'--devices','16','--batch','256'],check=True)
        forecasts, checks = {}, {}
        archive = TASK/'runtime'/('final-single-navhard-lossless' if split=='NAVHARD' else 'final-single-test')
        for item in roster:
            name = item['name']
            path = output/name/f'{split}-plans.json'
            signature = sha(path)
            meta = read(output/name/'complete.json')
            if meta['count'] != len(cohort) or meta['state_sha256'] != item['sha256'] or meta['predictions_sha256'] != signature:
                raise ValueError(f'Prediction provenance failed for {name}')
            if item['original_alias']:
                prior = archive/item['original_alias']/path.name
                if read(prior) != read(path):
                    raise ValueError(f'The original frozen single-plan predictions changed for {name}')
                checks[name] = sha(prior)
            forecasts[name] = {'path':str(dest/'predictions'/name/path.name),'sha256':signature}
        store(temp/'complete.json',{'split':split,'forecasts':forecasts,'original_six_replayed':checks,
                                    'rows':len(tokens),'input_receipt_sha256':sha(corpus/split/'complete.json')})


def score(version, workers):
    roster = models()
    split = 'NAVHARD' if version=='navhard' else 'TEST'
    inf = ROOT/'inference'/split/'complete.json'
    forecasts = read(inf)['forecasts']
    if set(forecasts) != {m['name'] for m in roster}:
        raise ValueError('Missing formal model predictions')
    with staged(ROOT/'scores'/version) as temp:
        output = temp/'official'
        args=SimpleNamespace(protocol=version,split=split,output=output,smoke=False,panel=None,
            verify_scenes=4,workers=workers,predictions=[f'{k}={d["path"]}' for k,d in forecasts.items()])
        evaluate_exact(args)
        proof = check_output(output,version,split,sorted(world_binding(split)),forecasts,smoke=False)
        store(temp/'complete.json',{'inference_sha256':sha(inf),'official':proof})


def report():
    roster = models()
    tables = {}
    for version in ('v1','v2','navhard'):
        split = 'NAVHARD' if version=='navhard' else 'TEST'
        cohort = world_binding(split)
        ids = sorted(cohort)
        folder = ROOT/'scores'/version
        receipt = read(folder/'official/complete.json')
        if read(folder/'complete.json')['official']['official_receipt_sha256'] != sha(folder/'official/complete.json'):
            raise ValueError('Native scoring receipt changed')
        mapping = score_navsim.load_mapping(score_navsim.HARD_MAPPING.read_bytes(),dict.fromkeys(ids),cohort) if version=='navhard' else None
        units, all_values = None, {}
        for m in roster:
            d = load_rows(folder/'official'/m['name']/'per-scene.csv.gz')
            if set(d) != set(ids):
                raise ValueError('Incomplete retained units')
            if mapping:
                scores,_,_,recordings = hard_units(d,mapping,cohort)
            else:
                scores = np.array([100*float(d[t]['score']) for t in ids])
                recordings = np.asarray([cohort[t]['log_name'].rsplit('_',2)[0] for t in ids])
            if units is not None and not np.array_equal(recordings,units):
                raise ValueError('Evaluation units were not paired')
            units = recordings
            value = receipt['models'][m['name']]['value']
            if abs(value-np.nanmean(scores)) > 1e-6:
                raise ValueError('Per-unit replay disagrees with the native summary')
            all_values[m['name']] = scores
        paired = {}
        for a,b in (('rank-levels','hard-regression'),('structured','rank-levels'),
                    ('levels','rank-levels'),('rank-levels','single-level')):
            diffs = [all_values[f'{a}-s{s}']-all_values[f'{b}-s{s}'] for s in (1,2,3)]
            paired[f'{a}_minus_{b}'] = {'by_recording':stat_unit(np.stack(diffs).mean(0),units),
                'individual_seed_points':[float(np.nanmean(d)) for d in diffs]}
        scores = {arm:[receipt['models'][f'{arm}-s{s}']['value'] for s in (1,2,3)] for arm in ARMS}
        tables[version] = {'by_seed':scores,'means':{k:float(np.mean(v)) for k,v in scores.items()},
                           'paired':paired,'units':len(units),'recordings':len(set(units)),
                           'native_sha256':sha(folder/'official/complete.json')}
    with staged(TASK/'results/first-objective-confirmation') as dest:
        store(dest/'complete.json',{'status':'COMPLETE_LATER_24_HEAD_CONFIRMATION','freeze_sha256':sha(FREEZE/'complete.json'),
                                    'models':24,'protocols':tables,'primary':'rank-levels_minus_hard-regression on NAVTEST v2'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','infer','score','report'))
    p.add_argument('--split',choices=('TEST','NAVHARD'))
    p.add_argument('--version',choices=('v1','v2','navhard'))
    p.add_argument('--workers',type=int,default=32)
    a = p.parse_args()
    if a.action == 'freeze':
        freeze()
    elif a.action == 'infer':
        infer(a.split)
    elif a.action == 'score':
        score(a.version,a.workers)
    else:
        report()
