"""Validate every finished sample using the unchanged nCoC dataset and collation on CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from alpamayo2_edge.config import Alpamayo2EdgeConfig


TASK=Path(__file__).resolve().parents[1]
MODEL=TASK.parent.parent/'Alpamayo/1210-edge-navsim-llm-only'
DATASET=None
COLLATE=None


def worker_setup(directory, checkpoint):
    global DATASET,COLLATE
    torch.set_num_threads(1)
    cfg=OmegaConf.load(MODEL/'configs/joint.yaml')
    cfg.data.train_dataset.index_dir=directory
    cfg.data.train_dataset.limit=None
    config=Alpamayo2EdgeConfig.from_pretrained(checkpoint,local_files_only=True)
    config._name_or_path=checkpoint
    DATASET=instantiate(cfg.data.train_dataset,_partial_=True,_convert_='partial')(model_config=config)
    COLLATE=instantiate(cfg.data.collator,_partial_=True,_convert_='partial')(model_config=config)


def check(i):
    sample=DATASET[i]
    if (sample['clip_id']!=DATASET.rows[i][0] or tuple(sample['ego_history_xyz'].shape)!=(1,20,3)
            or tuple(sample['ego_future_xyz'].shape)!=(1,64,3)
            or not bool(sample['ego_future_xyz'].isfinite().all())):
        raise ValueError(f'Invalid source or trajectory shape for {DATASET.rows[i][1]}')
    packed=COLLATE([sample])
    if not packed or any(isinstance(value,torch.Tensor) and value.numel()==0 for value in packed.values()):
        raise ValueError(f'Empty collated modal input for {DATASET.rows[i][1]}')
    return DATASET.rows[i][1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('index',type=Path)
    parser.add_argument('receipt',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    rank=json.loads((TASK/'inputs/navsafe-ranking.json').read_text())
    rows=json.loads((args.index/'TRAIN.json').read_text())
    if len(rows)!=len({r[0] for r in rows}) or not rows:
        raise ValueError('Duplicate or empty training index')
    with ProcessPoolExecutor(max_workers=args.workers,initializer=worker_setup,
                             initargs=(str(args.index.resolve()),rank['checkpoint'])) as pool:
        accepted=[]
        for key in pool.map(check,range(len(rows)),chunksize=4):
            accepted.append(key)
            if len(accepted)%200==0:
                print(f'NCoc records decoded {len(accepted)}/{len(rows)}',flush=True)
    result=dict(status='PASS',count=len(accepted),ids=accepted,checkpoint=rank['checkpoint'])
    pending=args.receipt.with_suffix('.tmp')
    pending.write_text(json.dumps(result,indent=2)+'\n')
    pending.replace(args.receipt)
    print(f'PASS {len(accepted)} nCoC samples decoded and collated on CPU',flush=True)


if __name__=='__main__':
    main()
