"""Provide HUG an import-isolated wrapper around the exact NAVTEST-qualified GTRS readout."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

TASK = Path(__file__).resolve().parents[2]
ROOT = TASK / 'runtime/edge-external/gtrs-teacher/matched-students'
ELIGIBLE = ROOT / 'gtrs-eligible-for-navsafe.json'


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def load_policy(checkpoint_path, device=None):
    config = read(checkpoint_path)
    if digest(ELIGIBLE)!=config['eligibility_sha256']:
        raise ValueError('GTRS eligibility ledger changed')
    proof = read(ELIGIBLE)
    arm = proof['selected']
    actor = proof['attempts'][arm]
    if config['arm']!=arm or digest(actor['actor'])!=actor['actor_sha256'] or digest(actor['config'])!=actor['config_sha256']:
        raise ValueError('Changed full-NAVTEST-selected GTRS actor')
    file = Path(actor['actor'])
    saved = sys.path[:]
    sys.path.insert(0,str(file.parent))
    try:
        spec=spec_from_file_location('gtrs_hug_qualified_native_readout',file)
        plugin=module_from_spec(spec)
        spec.loader.exec_module(plugin)
        return plugin.load_policy(actor['config'],device=device)
    finally:
        sys.path[:]=saved


def register():
    report = read(ELIGIBLE)
    if not report['selected']:
        raise ValueError('No actual NAVSIM-qualified GTRS configuration')
    arm = report['selected']
    home = Path(report['attempts'][arm]['config']).parent/'hug-transfer'
    home.mkdir(exist_ok=True)
    policy = home/'policy.json'
    plugin = Path(__file__).resolve()

    def write_once(path, obj):
        if path.exists() and read(path)!=obj:
            raise ValueError(f'Changed GTRS HUG transfer artifact {path}')
        if not path.exists():
            path.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')

    write_once(policy,{'arm':arm,'eligibility_sha256':digest(ELIGIBLE),'role':report['role']})
    entry = home/'hug-entry.json'
    write_once(entry,{'kind':'custom','method':arm,'plugin':str(plugin),'plugin_sha256':digest(plugin),
                          'weights':str(policy),'weights_sha256':digest(policy)})
    print(entry)


if __name__=='__main__':
    register()
