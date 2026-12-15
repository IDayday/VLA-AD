"""Select the frozen source-B actor in an independently staged simulator process."""
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

from policy import HERE, RUNTIME, TASK, read, sha


LOCK = RUNTIME / 'source-b-guard.json'
SOURCE = TASK / 'runtime/edge-evening'
ARMS = ('six-components-guard', 'drivor-mean')


def create_lock():
    deploy = TASK / 'src/edge_evening'
    refs = [SOURCE / 'frozen-policy.json', SOURCE / 'source-support.pt', SOURCE / 'support.json',
            deploy / 'selection.py', deploy / 'advantage.py', deploy / 'menu.py']
    entries = {}
    for arm in ARMS:
        receipt = SOURCE / 'policies' / arm / 'hug-entry.json'
        prior = read(receipt)
        if (prior['method'], prior['kind']) != (arm, 'custom'):
            raise ValueError(f'Expected frozen custom method {arm}')
        entries[arm] = {'plugin': {'path': prior['plugin'], 'sha256': prior['plugin_sha256']},
                        'checkpoint': {'path': prior['weights'], 'sha256': prior['weights_sha256']},
                        'dependencies': [{'path': str(ref), 'sha256': sha(ref)} for ref in [receipt, *refs]]}
    return {'backbone_sha256': read(TASK / 'delivery/edge-g2-actual-action/manifest.json')['frozen_g2_checkpoint_sha256'],
            'arms': entries}


def identities():
    from actor_extension import resolve_file

    data = read(LOCK)
    if data != create_lock():
        raise ValueError('Frozen source-B policy source or dependency changed')
    for entry in data['arms'].values():
        for ref in (entry['plugin'], entry['checkpoint'], *entry['dependencies']):
            resolve_file(ref)
    adapter_sources = ['actor_extension.py', 'extension_entry.py', 'extension_actor.py', 'extension_navsafe_scene.py',
                       'extension_alpa_python.sh', 'extension_navsafe.sh']
    return {'actor_lock_sha256': sha(LOCK), 'arms': data['arms'],
            'adapter_sources': {filename: sha(HERE / filename) for filename in adapter_sources}}


def launch_alpa():
    import alpa_runner as benchmark

    benchmark.ARMS = ARMS
    benchmark.weights = identities
    benchmark.SFT_PYTHON = HERE / 'extension_alpa_python.sh'
    benchmark.__file__ = __file__
    benchmark.main()


def launch_navsafe():
    import navsafe_runner as benchmark

    def run(command, **kwargs):
        if Path(command[0]) != HERE / 'navsafe.sh':
            raise ValueError('Unexpected NavSafe launch entry')
        return subprocess.run([HERE / 'extension_navsafe.sh', *command[1:]], **kwargs)

    benchmark.ROOT = RUNTIME / 'navsafe' / 'source-b'
    benchmark.ARMS = ARMS
    benchmark.weights = identities
    benchmark.subprocess = SimpleNamespace(run=run)
    benchmark.main()


if __name__ == '__main__':
    domain = os.environ['C4_EXTERNAL_EXTENSION_DOMAIN']
    if domain == 'lock':
        from alpasim_contract import write

        document = create_lock()
        if LOCK.is_file() and read(LOCK) != document:
            raise ValueError('Existing source-B actor identity differs')
        write(LOCK, document)
    elif domain == 'alpasim':
        launch_alpa()
    elif domain == 'navsafe':
        launch_navsafe()
    else:
        raise ValueError(f'Unknown source-B execution mode {domain}')
