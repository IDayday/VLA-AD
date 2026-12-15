"""Select the verified GA2 action head and the task-local rendering entry point."""
from hashlib import file_digest
import json
import os
from pathlib import Path

import native_services
from run_batch import load_yaml, save_yaml


def configure(run):
    batch = Path('/mnt/workspace/Alpamayo/1214-batch2-edge-navsim-drivor')
    checkpoint = batch / 'runs/formal-g2v2/epoch-09'
    proof = json.loads((checkpoint / 'accepted.json').read_text())
    with (checkpoint / 'state.pt').open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    if (proof['status'], proof['group'], proof['epoch'], proof['state_sha256']) != ('PASS', 'g2v2', 9, digest):
        raise ValueError('GA2 E9 identity check failed')
    folder = Path(__file__).resolve().parent
    # service_stack resolves bin/nurec-ppu relative to PROJECT. All other paths
    # (hoods, physics, driver, controller) are passed explicitly or already resolved.
    native_services.PROJECT = folder
    os.environ['WM_GA2_RUN'] = str(run)
    config = run / 'driver-config.yaml'
    driver = load_yaml(config)
    driver['model'].update(num_trajectory_samples=1, force_determinism=True, checkpoint_path=str(checkpoint))
    driver['model']['trajectory_selection']['strategy'] = 'ALWAYS_FIRST'
    save_yaml(config, driver)
    (run / 'ga2.json').write_text(json.dumps(dict(**proof, checkpoint=str(checkpoint),
        actor=str(batch / 'benchmarks/alpasim_actor.py'), device=os.environ['CUDA_VISIBLE_DEVICES']), indent=2))
    return ['/bin/bash', folder / 'driver.sh', '--config-path', run, '--config-name', config.name,
            'host=127.0.0.1', f'output_dir={run}/driver', f'hydra.run.dir={run}/hydra-driver']
