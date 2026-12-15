"""Frozen encoding cache on all 16 devices after a real DSW input check."""
from pathlib import Path
import argparse
import json
import subprocess
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
POOL = '/mnt/workspace/compute-pool/bin/pool'
GROUP = 'b16_s2_noise_query_cache_v1'


def main(name):
    DSW = ROOT / f'cache/query/{name}/DSW/rank00/COMPLETE.json'
    assert read(DSW)['status'] == 'COMPLETE_B16_S2_FROZEN_QUERY_CACHE_RANK'
    assert read(DSW)['pointwise_batch_roundoff_max'] < 1e-4
    code = ROOT / 'code/query_cache_v1.py'
    tasks = []
    for scope in ['real16', 'formal']:
        ident = f'b16_s2_query_{name}_{scope}_v1'
        receipt = ROOT / 'resources/tasks' / (ident + '.json')
        if receipt.exists():
            assert read(receipt)['group'] == GROUP
        else:
            cmd = [POOL, 'submit', '--id', ident, '--group', GROUP,
                   '--gpus', '16', '--cpus', '64', '--mem-gb', '128',
                   '--priority', '136', '--stall-seconds', '900',
                   '--code', str(ROOT / 'code/s201_actual_matching_v1.py')]
            if tasks: cmd += ['--after', tasks[0]]
            task = json.loads(subprocess.check_output(cmd + ['--', '{python}', '-u', '-B', str(code),
                             'launch', '--name', name, '--scope', scope, '--world', '16'], text=True))
            save(receipt, task)
        tasks.append(ident)
    save(ROOT / f'resources/QUERY_{name}_TASK_GRAPH_V1.json', dict(
        status='SUBMITTED_S2_OWN_NOISE_FROZEN_QUERY_CACHE', name=name, group=GROUP,
        DSW=ref(DSW), tasks=tasks, only_offline_frozen_encoding=True,
        exact_model_identity_required=True))
    print('QUERY_REAL16_AND_FORMAL_SUBMITTED', name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--name', choices=['S201_NORMAL', 'BASE33'], required=True)
    main(parser.parse_args().name)
