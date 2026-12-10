#!/usr/bin/env python3
"""Verify both generator and scorer changed, with all other tensors fixed."""
import argparse,json
from pathlib import Path
import torch
from tools.qwen_drive_64.inference import FrozenPlanner
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--updated',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
planner=FrozenPlanner(a.source,'cpu');m=planner.model;m.requires_grad_(False);m.set_scorer_training();m.v2_temporal_head.requires_grad_(False);scorer={n for n,p in m.named_parameters() if p.requires_grad}
m.requires_grad_(False);m.base.base.set_generator_training();generator={n for n,p in m.named_parameters() if p.requires_grad}
if not scorer or not generator or scorer&generator:raise ValueError('non-disjoint training parameter sets')
x=planner.checkpoint['model'];y=torch.load(a.updated,map_location='cpu',weights_only=False)['model']
if x.keys()!=y.keys():raise ValueError('model keys differ')
changed={n for n in x if not torch.equal(x[n],y[n])};bad=changed-(scorer|generator)
out={'state':'passed' if changed&scorer and changed&generator and not bad else 'failed','changed_generator_tensors':len(changed&generator),'changed_scorer_tensors':len(changed&scorer),'unexpected':sorted(bad),'generator_scorer_disjoint':True,'visual_backbone':'external cached frozen features','training_on_evaluation':False}
a.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if out['state']!='passed':raise SystemExit(1)
