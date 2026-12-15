"""Score four frozen continuation variants and match them to the same Waymo controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess

from readout import TASK


ROOT = TASK / 'runtime/edge-target-explore/bc-expansion'
PORTIONS = ('expanded', 'replay-a')
MODES = ('pure', 'joint-a33')
MODELS = tuple(f'bc-{arm}-{mode}' for arm in PORTIONS for mode in MODES)


def run():
    import json

    forecasts = ROOT / 'NAVTEST/forecasts.json'
    config = json.loads(forecasts.read_bytes())
    shell = ['bash', str(TASK / 'src/edge_waymo/run_extension.sh')]

    def score(name):
        x = config['strategies'][name]
        for operation, opts in [('freeze', ['--weights', x['policy']['path'], '--program', x['actor']['path'],
                                            '--proof', str(forecasts), '--weight-sha', x['policy']['sha256']]),
                                ('infer', []), ('score', [])]:
            subprocess.run([*shell, operation, name, *opts], check=True, cwd=TASK)

    with ThreadPoolExecutor(2) as executor:
        list(executor.map(score, MODELS))


def pair():
    from waymo_ab import FREEZE, HEADS, OUT, RUNTIME, bind, extension, once, paired_intervals, read

    base = OUT / 'dlc/accepted.json'
    features = OUT / 'extensions/dlc/features-complete.json'
    originals = {'initial-pure': 'anchor-bc-mean-pure-control', 'initial-joint-a33': 'anchor-bc-mean-joint-a33'}
    models = {**{k: k for k in MODELS}, **originals}
    registered = read(ROOT / 'NAVTEST/forecasts.json')['strategies']
    data = {}
    for k, native in models.items():
        folder = HEADS / native / 'dlc'
        accept, rows = extension(folder, native, base, features)
        if k in MODELS and read(folder.parent / 'freeze.json')['weights']['sha256'] != registered[k]['policy']['sha256']:
            raise ValueError('The scored Waymo continuation differs from its matched tested NAV identity')
        data[k] = (accept, rows, bind(folder / 'accepted.json'))
    frozen = read(FREEZE)
    label = read(RUNTIME / 'labels.json')
    tests = {}
    for scope in ('paired', 'complete_history_only'):
        chosen = [k for k in frozen['targets'] if scope == 'paired' or k not in frozen['padding_targets']]
        cats = {}
        for f in chosen:
            cats.setdefault(label[f]['category'], []).append(f)
        if any(set(rows) != set(frozen['targets']) for _, rows, _ in data.values()):
            raise ValueError('Waymo vote population differs')
        differential = {}
        for mode in MODES:
            k = 'bc-expanded-' + mode
            for other in ('bc-replay-a-' + mode, 'initial-' + mode):
                j = paired_intervals({'native-soft-mix': data[k][1], 'original': data[other][1]}, cats, True)['original']
                differential[k + ' minus ' + other] = {'difference': j['main_minus_comparator'], 'ci95': j['ci95']}
        tests[scope] = {'frames': len(chosen), 'scenes': len({f.rsplit('-', 1)[0] for f in chosen}),
                        'RFS': {k: v[0]['results'][scope]['rfs_overall'] for k, v in data.items()},
                        'ADE4': {k: v[0]['results'][scope]['common_4s']['ade_4s_m'] for k, v in data.items()}, 'contrasts': differential}
    evidence = {'source': bind(features), 'native_receipts': {k: x[2] for k, x in data.items()},
                'sweep': 'single fixed trained extension, no selection on Waymo', 'Spotlight': None, 'matched': tests}
    once(ROOT / 'WOD/accepted.json', evidence)
    print(tests, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('run', 'pair'))
    args = p.parse_args()
    {'run': run, 'pair': pair}[args.phase]()
