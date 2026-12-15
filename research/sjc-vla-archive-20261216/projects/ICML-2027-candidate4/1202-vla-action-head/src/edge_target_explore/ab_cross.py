"""Complete the previously unrun secondary NAVTEST protocols for the stage A/B identities."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from anchor_explore import TASK, digest, read, unchanged


LAB = TASK / 'runtime/edge-target-explore'
SOURCE = LAB / 'NAVTEST'
HOME = LAB / 'stage-ab-cross'
MODELS = {'A': {'name': 'v1-e25-a33', 'role': 'v1', 'cross': 'v2'},
          'B': {'name': 'v2-e80-a50', 'role': 'v2', 'cross': 'v1'}}


def run(role):
    choice = MODELS[role]
    name, primary, protocol = (choice[k] for k in ('name', 'role', 'cross'))
    source_ledger = SOURCE / f'{primary}-ledger.json'
    canonical = read(source_ledger)
    selection = canonical['target_search'][name]
    forecast = SOURCE / f'{name}.json'
    if not selection['eligible'] or selection['forecast_sha256'] != digest(forecast):
        raise ValueError('The formal qualified trajectory changed')
    directory = HOME / role
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / protocol
    proof = output / 'complete.json'
    if not proof.is_file():
        with TemporaryDirectory(dir=directory) as tmp:
            stage = Path(tmp) / protocol
            command = [sys.executable, '-Bu', 'src/score_policies.py', '--protocol', protocol, '--split', 'TEST',
                       '--workers', '10', '--verify-scenes', '16', '--predictions', f'{name}={forecast}',
                       '--output', str(stage)]
            subprocess.run(command, cwd=TASK, check=True, env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                           'OPENBLAS_NUM_THREADS': '1'})
            stage.rename(output)
    native = read(proof)
    if (native['protocol'] != protocol or native['scenes'] != 12146 or not native['full_split_covered']
            or native['predictions'][name]['sha256'] != selection['forecast_sha256']):
        raise ValueError('The secondary protocol did not use the exact same full externalized commands')
    model = native['models'][name]
    ec = model['metric_counts'].get('two_frame_extended_comfort')
    if protocol == 'v2' and ec != 10040:
        raise ValueError('The secondary v2 protocol changed the actual comfort population')
    report = {'strategy': name, 'role_protocol': primary, 'cross_protocol': protocol, 'cross_value': model['value'],
              'n': native['scenes'], 'qualified_ledger': digest(source_ledger), 'forecast_sha256': selection['forecast_sha256'],
              'native_receipt_sha256': digest(proof), 'valid_EC': ec, 'role_value': selection['value'],
              'selection': 'Secondary full evaluation only'}
    unchanged(directory / 'accepted.json', report)
    print(role, name, primary, selection['value'], protocol, model['value'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('role', choices=MODELS)
    run(p.parse_args().role)
