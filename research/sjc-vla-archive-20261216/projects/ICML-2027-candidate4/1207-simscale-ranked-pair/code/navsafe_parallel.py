"""Replay independent NavSafe scenes concurrently with unchanged native scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from queue import Empty, Queue
import socket
import subprocess
from types import SimpleNamespace

import navsafe_eval as native


BASE = native.baseline
ROOT = native.ROOT


def validated_setup():
    freeze = ROOT/'freeze.json'
    schedule = ROOT/'schedule.json'
    lock, roster = native.read(freeze), native.read(schedule)
    sha = BASE.sha(freeze)
    if (roster['phase_freeze_sha256'] != sha or native.identities() != lock['frozen_weights']
            or any(BASE.sha(source) != signed for source,signed in lock['sources_sha256'].items())):
        raise ValueError('The native NavSafe cameras, policies, or benchmark case list changed')
    BASE.ROOT=ROOT

    def bounded(command, **options):
        if options.get('timeout') != 3600:
            raise ValueError('Unexpected native NavSafe renderer options')
        options['timeout']=14400
        return native.invoke(command,**options)

    BASE.subprocess=SimpleNamespace(run=bounded,STDOUT=subprocess.STDOUT)
    return sha,lock,roster


def run(args):
    freeze,lock,roster=validated_setup()
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    engineering=args.phase=='engineering'
    expected=1 if engineering else 16
    if len(devices)!=expected or len(set(devices))!=expected or not all(devices):
        raise ValueError(f'Expected {expected} distinct physical devices')
    lanes=int(os.environ.get('C4_NS_LANES','4'))
    if lanes not in (1,2,4):
        raise ValueError('Unexpected number of concurrent NavSafe processes per card')
    if engineering:
        tokens=('0027991369e05ab2',lock['gate_tokens'][0])
    else:
        tokens=roster['layouts']['8']['shards'][args.shard]
    arm_names=native.few_arguments()
    index={record['token']:record for record in lock['rows']}
    manifest=ROOT/args.output
    manifest.mkdir(exist_ok=True)
    work=Queue()
    for token in tokens:
        for arm in arm_names:
            work.put_nowait((token,arm))
    def worker(slot,device):
        seen={}
        while True:
            try:
                token,arm=work.get_nowait()
            except Empty:
                return seen
            result=BASE.settle(manifest,index[token],arm,device,slot,engineering)
            seen[token,arm]=result['observed']['first']
    visible=devices*lanes
    first={}
    with ThreadPoolExecutor(len(visible)) as pool:
        entries=[pool.submit(worker,i,device) for i,device in enumerate(visible)]
        for entry in entries:
            first.update(entry.result())
    if len(first)!=len(tokens)*len(arm_names) or any(first[token,arm_names[0]]!=first[token,arm_names[1]] for token in tokens):
        raise ValueError('Native NavSafe rollouts do not cover the paired initial observations')
    native.write(manifest/'accepted.json',{'status':'VERIFIED_REAL_NAVSAFE_ROLLOUTS', 'mode':('engineering' if engineering else 'full'),
                 'scenes':sorted(tokens),'arms':list(arm_names),'devices':devices,'lanes_per_device':lanes,
                 'hostname':socket.gethostname(),'freeze_sha256':freeze,'schedule_sha256':BASE.sha(ROOT/'schedule.json')})


if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('phase',choices=('engineering','balanced'))
    cmd.add_argument('output')
    cmd.add_argument('--shard',type=int,choices=range(8))
    opts=cmd.parse_args()
    if not opts.output or '/' in opts.output or opts.output in {'.','..'} or (opts.phase=='balanced' and opts.shard is None):
        cmd.error('An explicit output folder and a production shard index are required')
    run(opts)
