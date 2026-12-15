"""Run the frozen local-consensus comparison on the unchanged native simulators."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import actor_extension
from actor_extension import resolve_file
from policy import DELIVERY, G2, HERE, RUNTIME, TASK, read, sha


ARMS = ('behavior-pull-e80-r400', 'hard-behavior')
SOURCE = TASK / 'runtime/edge-local-consensus'
LOCK = RUNTIME / 'local-consensus-actors.json'
ADAPTER = ('local_c4_entry.py', 'local_c4_alpa_driver.sh', 'local_c4_alpa.sh', 'local_c4_navsafe_scene.py',
           'local_c4_navsafe.sh', 'actor_extension.py')


def reference(path):
    return {'path': str(path), 'sha256': sha(path)}


def lock():
    frozen = SOURCE / 'frozen-policy.json'
    source = read(frozen)
    official = SOURCE / 'official/TEST/v2-verified.json'
    results = read(official)
    if source['single_nomination'] != ARMS[0] or not set(ARMS).issubset(source['formal_arms']) or not set(ARMS).issubset(results['scores']):
        raise ValueError('The named continuous and hard controls must be frozen source comparisons')
    deploy = TASK / 'src/edge_evening'
    models = [TASK / 'runtime/edge-scale-support/trained/six-components/weights.pt',
              *(TASK / f'runtime/edge-full-controls/trained-v1/sft-g2/drivor-v1-{seed}/weights.pt' for seed in (270991, 270992, 270993))]
    refs = [frozen, official, TASK / 'runtime/edge-evening/source-support.pt',
            *(deploy / name for name in ('dense_eval.py', 'dense.py', 'local_consensus.py', 'credible_ties.py',
                                          'menu.py', 'selection.py', 'advantage.py')),
            *(TASK / f'src/{name}/model.py' for name in ('edge_proposals', 'edge_student'))]
    for model in models:
        metadata = model.with_name('complete.json')
        if read(metadata)['weights_sha256'] != sha(model):
            raise ValueError(f'Changed source-frozen local-consensus component: {model}')
        refs.extend((model, metadata))
    entries = {}
    for arm in ARMS:
        receipt = SOURCE / 'policies' / arm / 'hug-entry.json'
        identity = read(receipt)
        if (identity['kind'], identity['method']) != ('custom', arm):
            raise ValueError('The two arms must be the previously shipped source implementations')
        plugin = {'path': identity['plugin'], 'sha256': identity['plugin_sha256']}
        weights = {'path': identity['weights'], 'sha256': identity['weights_sha256']}
        if resolve_file(plugin) != deploy / 'local_deploy.py' or read(resolve_file(weights)) != {'name': arm, 'freeze': sha(frozen)}:
            raise ValueError('Policy implementation or frozen source selection changed')
        entries[arm] = {'plugin': plugin, 'checkpoint': weights, 'dependencies': [reference(path) for path in [receipt, *refs]]}
    return {'backbone_sha256': read(DELIVERY / 'manifest.json')['frozen_g2_checkpoint_sha256'], 'arms': entries,
            'source_test_v2': {name: results['scores'][name] for name in ARMS},
            'readout': {ARMS[0]: {'epsilon': .008, 'radius_m': 4., 'bounded_pull': True}, ARMS[1]: {'epsilon': .0025, 'bounded_pull': False}}}


def identities():
    document = read(LOCK)
    for entry in document['arms'].values():
        for item in (entry['plugin'], entry['checkpoint'], *entry['dependencies']):
            resolve_file(item)
    return {'manifest_sha256': sha(LOCK), 'model': document, 'adapter_sha256': {name: sha(HERE / name) for name in ADAPTER}}


def prepare():
    from alpa_runner import population, write
    from navsafe_balanced import FORECAST
    from navsafe_runner import ROOT

    document = lock()
    if LOCK.exists() and read(LOCK) != document:
        raise ValueError('Do not change a frozen external comparison on resumption')
    write(LOCK, document)
    nav = ROOT / 'local-consensus'
    base = read(ROOT / 'freeze.json')
    base['frozen_weights'] = identities()
    freeze = nav / 'freeze.json'
    if freeze.exists() and read(freeze) != base:
        raise ValueError('NavSafe camera, cohort or candidate policy binding changed')
    write(freeze, base)
    schedule = read(FORECAST)
    schedule['phase_freeze_sha256'] = sha(freeze)
    write(nav / 'schedule.json', schedule)
    source = sorted(population())
    write(RUNTIME / 'local-consensus-populations.json', {'actor_manifest_sha256': sha(LOCK), 'alpasim_expected': 875,
          'alpasim_gate': source[:16], 'alpasim_shards': [source[16:][i::8] for i in range(8)], 'navsafe_expected': 280,
          'navsafe_gate': base['gate_tokens'], 'navsafe_shards': schedule['layouts']['4']['shards'],
          'navsafe_freeze_sha256': sha(freeze), 'navsafe_schedule_sha256': sha(nav / 'schedule.json')})


def navsafe(args):
    import navsafe_runner as benchmark

    def run(command, **kwargs):
        if Path(command[0]) != HERE / 'navsafe.sh':
            raise ValueError('Unexpected NavSafe native launch path')
        return subprocess.run([HERE / 'local_c4_navsafe.sh', *command[1:]], **kwargs)

    benchmark.ROOT /= 'local-consensus'
    benchmark.ARMS, benchmark.weights = ARMS, identities
    benchmark.subprocess = SimpleNamespace(run=run, STDOUT=subprocess.STDOUT)
    if args[0] == 'balanced':
        import navsafe_balanced as balanced

        balanced.ROOT, balanced.FORECAST, balanced.weights = benchmark.ROOT, benchmark.ROOT / 'schedule.json', identities
        parser = balanced.argparse.ArgumentParser()
        parser.add_argument('output')
        parser.add_argument('--shard', required=True, type=int, choices=range(4))
        staged = parser.parse_args(args[1:])
        staged.shards, staged.arms = 4, list(ARMS)
        balanced.launch(staged)
    else:
        sys.argv[1:] = args
        benchmark.main()


def alpasim(args):
    import alpa_runner as benchmark

    benchmark.ARMS, benchmark.weights = ARMS, identities
    benchmark.SFT_PYTHON = HERE / 'local_c4_alpa_driver.sh'
    benchmark.__file__ = __file__
    sys.argv[1:] = args
    benchmark.main()


def actor(domain, args):
    if domain == 'alpasim':
        import alpa_policy_server as server
    else:
        import navsafe_policy_server as server
    def load(arm, **settings):
        edge = G2('expert', **settings)
        path = sys.path[:]
        edge_model = sys.modules.pop('model', None)
        try:
            # The source deployment imports its own model module while the
            # backbone has already bound the distinct inference model class.
            with patch.object(actor_extension, 'G2', lambda *args, **kwargs: edge):
                return actor_extension.locked_actor(LOCK, arm, **settings)
        finally:
            sys.path[:] = path
            if edge_model is not None:
                sys.modules['model'] = edge_model

    server.ARMS = ARMS
    server.G2 = load
    sys.argv[1:] = args
    server.main()


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare()
    elif sys.argv[1] == 'actor':
        actor(sys.argv[2], sys.argv[3:])
    elif os.environ.get('C4_EXTERNAL_LOCAL_DOMAIN') == 'navsafe':
        navsafe(sys.argv[1:])
    else:
        alpasim(sys.argv[1:])
