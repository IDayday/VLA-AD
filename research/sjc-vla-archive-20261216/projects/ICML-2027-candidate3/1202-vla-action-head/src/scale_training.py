"""Matched longer training after every first-stage family selected its last saved epoch."""
import json
import os
from pathlib import Path
import subprocess
import sys

from campaign import configs
from pack_labels import atomic_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'runs/head-scale-v1'


def main():
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices)) != 16:
        raise RuntimeError('Expected sixteen assigned devices')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for device, (name, config, seed) in zip(devices, configs(), strict=True):
        folder = OUTPUT / name
        folder.mkdir(exist_ok=True)
        config = {**config, 'width': 320, 'dropout': 0.15}
        model_config = folder / 'model-config.json'
        atomic_json(model_config, config)
        argv = [sys.executable, '-u', '-B', str(ROOT/'src/train_head.py'), 'train', '--config', str(model_config),
                '--seed', str(seed), '--out', str(folder), '--batch', '256', '--epochs', '64', '--save-every', '8', '--lr', '0.0008']
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': device}
        log = (folder/'launch.log').open('a')
        tasks.append((name, subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env), log))
    failed = []
    for name, task, log in tasks:
        if task.wait():
            failed.append(name)
        log.close()
    if failed:
        raise RuntimeError(f'Failed scale runs {failed}')
    atomic_json(OUTPUT/'PASS.json', {'status':'PASS','policies':len(tasks),'epochs':64,'width':320,'batch':256})


if __name__ == '__main__':
    main()
