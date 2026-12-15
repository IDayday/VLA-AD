"""Run the source-frozen, HUG-verified ungated readout on the existing native simulators."""

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import local_c4_entry as local
from actor_extension import resolve_file
from policy import DELIVERY, HERE, RUNTIME, TASK, read, sha


ARM = 'local-same-epsilon-ungated'
ARMS = (ARM,)
LOCK = RUNTIME / 'ungated-actor.json'
NAV = RUNTIME / 'navsafe/ungated'
ALPA = RUNTIME / 'alpasim/ungated'
HUG = TASK / 'runtime/edge-evening/hugsim/corrected_heading_v1' / ARM / 'full/complete.json'
ENTRY = TASK / 'runtime/edge-evening/policies' / ARM / 'isolated/hug-entry.json'
PACKAGE = TASK / 'delivery/edge-g2-94-92'
HUG_COMMAND = TASK / 'records/edge-cluster/tasks/c4-e4-hug-same-epsilon-ungated-corrected-full-isolated.json'
NAV_KNOWN = RUNTIME / 'navsafe/local-consensus/paired-aggregate-v1/complete.json'
TUNE = TASK / 'runtime/edge-local-consensus/tune-confirmation/official/TUNE/same-epsilon-ungated.json'
TEST = TASK / 'runtime/edge-local-consensus/control-audit/official/TEST/same-epsilon-ungated.json'
ADAPTER = ('ungated_entry.py', 'ungated_navsafe.sh', 'ungated_navsafe_scene.py', 'ungated_alpa.sh', 'ungated_alpa_driver.sh',
           'actor_extension.py', 'local_c4_entry.py')


def lock_document():
    entry = read(ENTRY)
    if (entry['kind'], entry['method']) != ('custom', ARM):
        raise ValueError('Expect the isolated ungated HUG actor used by the completed suite')
    plugin = {'path': entry['plugin'], 'sha256': entry['plugin_sha256']}
    checkpoint = {'path': entry['weights'], 'sha256': entry['weights_sha256']}
    cfg = read(resolve_file(checkpoint))
    release = read(PACKAGE/'policy.json')
    if cfg['name'] != ARM or cfg['mode'] != 'same-epsilon-ungated' or (release['epsilon'], release['direct_weight']) != (.008, 1/3):
        raise ValueError('The admitted ungated readout, threshold or pull strength changed')
    history = read(HUG)
    if (history['controller'], history['scenes'], history['arm'], history['stage']) != ('corrected_heading_v1', 436, ARM, 'full'):
        raise ValueError('Require the complete registered corrected-heading HUG deployment')
    plan = read(HUG_COMMAND)
    argv = plan['argv']
    if not argv[-5].endswith('hug_isolated_runner.py') or argv[-4:] != ['launch', 'corrected_heading_v1', ARM, 'full']:
        raise ValueError('Completed HUG command did not use the same named readout')
    known = [HUG, HUG_COMMAND, NAV_KNOWN, TUNE, TEST]
    assets = [{'path': path, 'sha256': digest} for path, digest in cfg['assets'].items()]
    assets += [{'path': str(PACKAGE/value['path']), 'sha256': value['sha256']} for value in release['weights'].values()]
    assets += [local.reference(item) for item in [ENTRY, PACKAGE/'verification.json', *known]]
    for item in (plugin, checkpoint, *assets):
        resolve_file(item)
    delivery = read(DELIVERY/'manifest.json')['frozen_g2_checkpoint_sha256']
    if read(PACKAGE/'verification.json')['backbone']['weights_sha256'] != delivery:
        raise ValueError('HUG release and real external execution must use the exact same G2 backbone')
    return {'backbone_sha256': delivery, 'arms': {ARM: {'plugin': plugin, 'checkpoint': checkpoint, 'dependencies': assets}},
            'readout': {'mode': cfg['mode'], 'epsilon': .008, 'direct_weight': 1/3, 'support_gate': False},
            'registration_sequence': 'Added after complete corrected-heading HUG and old NavSafe results; no NavSafe or AlpaSim fitting or selection',
            'prior_hug_436_metrics': history['scores']}


def identities():
    document = read(LOCK)
    entry = document['arms'][ARM]
    for item in (entry['plugin'], entry['checkpoint'], *entry['dependencies']):
        resolve_file(item)
    return {'manifest_sha256': sha(LOCK), 'model': document, 'adapter_sha256': {f: sha(HERE/f) for f in ADAPTER}}


def freeze():
    from alpa_runner import population, write
    from navsafe_balanced import FORECAST
    from navsafe_runner import ROOT

    def immutable(path, value):
        if path.is_file():
            if read(path) != value:
                raise ValueError(f'Existing fixed ungated registration is different: {path}')
        else:
            write(path, value)

    fresh = lock_document()
    registered = read(LOCK)['registered_utc'] if LOCK.is_file() else datetime.now(timezone.utc).isoformat()
    immutable(LOCK, {**fresh, 'registered_utc': registered})
    nav = read(ROOT / 'freeze.json')
    immutable(NAV/'freeze.json', {**nav, 'frozen_weights': identities()})
    scheduling = read(FORECAST)
    immutable(NAV/'schedule.json', {**scheduling, 'phase_freeze_sha256': sha(NAV/'freeze.json')})
    clips = sorted(population())
    if len(clips) != 875:
        raise ValueError('Require exactly the same full native AlpaSim source split')
    immutable(RUNTIME/'ungated-populations.json', {'actor_sha256': sha(LOCK), 'alpa_scenes': clips, 'alpa_gate': clips[:16],
              'alpa_shards': [clips[16:][i::16] for i in range(16)], 'nav_scenes': [x['token'] for x in nav['rows']],
              'nav_gate': nav['gate_tokens'], 'nav_shards': scheduling['layouts']['4']['shards']})


def navsafe(args):
    import navsafe_balanced as balanced
    import navsafe_runner as benchmark

    def run(command, **kwargs):
        if Path(command[0]) != HERE/'navsafe.sh':
            raise ValueError('Unexpected NavSafe scene launcher')
        kwargs['timeout'] = 5400
        return subprocess.run([HERE/'ungated_navsafe.sh', *command[1:]], **kwargs)

    benchmark.ROOT, benchmark.ARMS, benchmark.weights = NAV, ARMS, identities
    benchmark.subprocess = SimpleNamespace(run=run, STDOUT=subprocess.STDOUT)
    if args[0] == 'balanced':
        parser = balanced.argparse.ArgumentParser()
        parser.add_argument('output')
        parser.add_argument('--shard', required=True, type=int, choices=range(4))
        opts = parser.parse_args(args[1:])
        opts.shards, opts.arms = 4, list(ARMS)
        balanced.ROOT, balanced.FORECAST, balanced.weights = NAV, NAV/'schedule.json', identities
        balanced.launch(opts)
    else:
        sys.argv[1:] = args
        benchmark.main()


def alpasim(args):
    import alpa_runner as benchmark

    benchmark.ARMS, benchmark.weights = ARMS, identities
    benchmark.SFT_PYTHON = HERE/'ungated_alpa_driver.sh'
    benchmark.__file__ = __file__
    sys.argv[1:] = args
    benchmark.main()


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        freeze()
    elif sys.argv[1] == 'actor':
        with patch.multiple(local, LOCK=LOCK, ARMS=ARMS):
            local.actor(sys.argv[2], sys.argv[3:])
    elif os.environ.get('C4_EXTERNAL_LOCAL_DOMAIN') == 'navsafe':
        navsafe(sys.argv[1:])
    else:
        alpasim(sys.argv[1:])
