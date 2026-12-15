"""Use the real g2 model, data loader, and collator to backprop each sample."""

import argparse
import json
from pathlib import Path
import time

from accelerate.utils import send_to_device
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch
from navsim_data import load, observation


TASK=Path(__file__).resolve().parents[1]
EDGE=Path('/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--index-dir', type=Path, default=TASK/'data/train/index')
    parser.add_argument('--receipt', type=Path, default=TASK/'records/edge-acceptance.json')
    args=parser.parse_args()
    cfg=OmegaConf.load(EDGE/'configs/g2.yaml')
    cfg.data.train_dataset.index_dir=str(args.index_dir)
    torch.manual_seed(42)
    torch.cuda.set_device(0)
    device=torch.device('cuda:0')
    model=instantiate(cfg.model,_convert_='partial').to(device).train()
    dataset=instantiate(cfg.data.train_dataset,_partial_=True,_convert_='partial')(model_config=model.config)
    collator=instantiate(cfg.data.collator,_partial_=True,_convert_='partial')(model_config=model.config)
    if len(dataset)!=3:
        raise ValueError('Expected the three synthetic scenes')
    evidence=[]
    declared=json.loads((TASK/'inputs/scenes.json').read_text())
    torch.cuda.reset_peak_memory_stats()
    for index in range(len(dataset)):
        t=time.monotonic()
        sample=dataset[index]
        token, log, frame=dataset.rows[index]
        case=declared[index]
        if case['token'] != token or sample['clip_id'] != token:
            raise ValueError('Sample ID does not match the edited scene')
        root, frames, inputs=load(dataset.directory/f'{log}.inputs.pkl')
        stored=observation(root, [frames[k] for k in range(frame-3,frame+1)], *inputs[frame],
                           dataset.wide, dataset.bounds)
        images=stored['image_frames']
        if tuple(images.shape)!=(22,1,3,480,832) or stored['ego_history_xyz'].shape!=(1,20,3):
            raise ValueError('Malformed camera or ego history')
        if set(stored['camera_indices'].tolist())!={0,1,2,3,5,6} or int(stored['absolute_timestamps'].max())!=0:
            raise ValueError('Invalid camera slots or decision timestamp')
        future=sample['ego_future_xyz']; rotations=sample['ego_future_rot']
        if future.shape!=(1,64,3) or rotations.shape!=(1,64,3,3) or not future.isfinite().all():
            raise ValueError('Malformed trajectory')
        targets=torch.tensor(case['poses_local'][1:])
        torch.testing.assert_close(future[0,:,:2], targets[:,:2], rtol=0, atol=1e-5)
        torch.testing.assert_close(rotations[0,:,1,0], targets[:,2].sin(), rtol=0, atol=1e-5)
        batch=send_to_device(collator([sample]),device)
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output=model(**batch)
        if not torch.isfinite(output.loss):
            raise ValueError('Non-finite loss')
        output.loss.backward()
        action_grads=[parameter.grad.detach() for name,parameter in model.named_parameters()
                      if name.startswith('expert.') and parameter.grad is not None]
        if not action_grads:
            raise ValueError('No action expert gradients')
        stats=torch.stack([g.float().norm() for g in action_grads]); expert_norm=float(stats.norm())
        if not bool(stats.isfinite().all()) or expert_norm<=0:
            raise ValueError('Invalid action expert gradients')
        row=dict(sample_token=sample['clip_id'], image_count=int(images.shape[0]), camera_ids=[0,1,2,3,5,6],
                 future_shape=list(future.shape), trajectory_xyz_matches_source=True,
                 loss=float(output.loss.detach()), expert_grad_norm=expert_norm,
                 expert_gradient_tensors=len(action_grads), seconds=round(time.monotonic()-t,2))
        evidence.append(row); print(row,flush=True)
        del output,batch,action_grads,stats
    payload=dict(status='PASS', cases=evidence, model=str(cfg.model.pretrained_model_name_or_path),
                 training_stage=cfg.model.training_stage, source_config=str(EDGE/'configs/g2.yaml'),
                 index_dir=str(args.index_dir),
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(), device=torch.cuda.get_device_name(0),
                 torch=torch.__version__)
    p=args.receipt; temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(payload,indent=2)+'\n'); temp.replace(p)


if __name__=='__main__':
    main()
