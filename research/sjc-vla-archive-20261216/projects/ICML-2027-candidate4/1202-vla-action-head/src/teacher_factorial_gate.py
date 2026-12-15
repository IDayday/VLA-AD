"""Check the crossed observation and teacher on each real DLC device against the DSW trial."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import torch

from teacher_factorial import RUNTIME, bound, verify
from qwen_isolated_final import read, sha
from train_direct import dump


def main():
    manifest, binding, dsw = bound(True)
    verify(True)
    names = [t['name'] for t in binding['trials']]
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(names) != 6 or len(devices) != 16 or len(set(devices)) != 16 or torch.cuda.device_count() != 16:
        raise ValueError('Check all six engineering objectives on a physical 16-PPU allocation')
    root = RUNTIME/'teacher_factorial_16gate'
    root.mkdir(exist_ok=True)
    def lane(i):
        name = names[i % len(names)]
        p = root/f'lane-{i:02}'
        p.mkdir(exist_ok=True)
        with (p/'run.log').open('a') as log:
            subprocess.run([sys.executable,'-B','src/teacher_factorial.py','train','--smoke','--trial',name,
                            '--gate-rank',str(i)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i]),
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        first = torch.load(dsw/name/'weights.pt', map_location='cpu', weights_only=True)['state_dict']
        second = torch.load(p/name/'weights.pt', map_location='cpu', weights_only=True)['state_dict']
        if set(first) != set(second):
            raise ValueError('Changed physical-card model layout')
        max_difference = max((a.double()-second[k].double()).abs().max().item() for k,a in first.items())
        source = read(dsw/name/'complete.json')
        result = read(p/name/'complete.json')
        if max_difference > 2e-5 or any(source[k] != result[k] for k in
                ('first_exposure_sha256','full_exposure_sha256_chain','initial_seed_state_sha256','scene_exposures')):
            raise ValueError('The 16-card update does not reproduce its matched DSW trial')
        return {'device':devices[i], 'trial':name, 'state_tensors':len(first), 'max_abs':max_difference}
    with ThreadPoolExecutor(16) as pool:
        receipts = list(pool.map(lane,range(16)))
    dump(root/'complete.json',{'status':'passed_on_16_physical_devices','input_sha256':sha(manifest),
                              'actual_training_observations':6,'source_sha256':sha(Path(__file__)), 'lanes':receipts})


if __name__ == '__main__':
    main()
