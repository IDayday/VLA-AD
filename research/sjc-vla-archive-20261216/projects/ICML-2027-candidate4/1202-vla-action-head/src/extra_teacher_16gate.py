"""Replay real TRAIN-only student updates across the assigned 16 devices."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from score_pack import digest
from train_direct import dump


def main():
    binding=Path('runtime/extra_teacher_dsw_inputs/input-binding.json');source=Path('runtime/extra_teacher_dsw_grid')
    d=json.loads(binding.read_text());names=[r['name'] for r in d['trials']]
    devices=os.getenv('CUDA_VISIBLE_DEVICES',','.join(map(str,range(16)))).split(',')
    if len(devices)!=16 or len(set(devices))!=16 or len(names)!=9:raise ValueError('Need 16 real independent lanes and nine engineering trials')
    def run(rank):
        name=names[rank%len(names)];folder=Path(f'runtime/extra_teacher_16_sanity/card-{rank:02}')
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/'train.log').open('a') as stream:
            subprocess.run([sys.executable,'-u','-B','src/extra_teacher_students.py','train','--binding',str(binding),'--out',str(folder),'--trial',name],
                 env={**os.environ,'CUDA_VISIBLE_DEVICES':devices[rank]},stdout=stream,stderr=subprocess.STDOUT,check=True)
        left,right=[torch.load(p/name/'weights.pt',map_location='cpu',weights_only=True)['state_dict'] for p in (source,folder)]
        if left.keys()!=right.keys():raise ValueError('State layouts disagree')
        maximum=max((a.double()-right[k].double()).abs().max().item() for k,a in left.items())
        if maximum>2.e-5:raise ValueError(f'DSW student optimizer disagrees on lane {rank}: {maximum}')
        return {'rank':rank,'device':devices[rank],'trial':name,'state_tensors':len(left),'maximum_absolute_weight_difference':maximum}
    with ThreadPoolExecutor(16) as pool:proof=list(pool.map(run,range(16)))
    dump(Path('records/extra-teacher-16gate.json'),{'actual_devices':16,'training_scene_count':6,'binding_sha256':digest(binding),'runs':proof})
    print('Compared 16 true TRAIN-only student runs to DSW final states',flush=True)


if __name__=='__main__':main()
