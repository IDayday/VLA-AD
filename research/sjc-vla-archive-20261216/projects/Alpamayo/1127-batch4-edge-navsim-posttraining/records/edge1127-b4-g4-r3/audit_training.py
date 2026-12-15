"""Persist rank-zero parameter membership, probe changes, and scientific progress."""
from pathlib import Path
import hashlib
import json
import os
import time
import torch
from transformers import TrainerCallback

def write(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,allow_nan=False)+'\n'); temp.replace(path)

class Audit(TrainerCallback):
    def on_train_begin(self,args,state,control,model,**kwargs):
        if not state.is_world_process_zero: return
        self.out=Path(args.output_dir); self.start=time.time()
        named=dict(model.named_parameters()); self.stage=model.training_stage
        table=[(n,p.numel(),p.requires_grad) for n,p in named.items()]
        if self.stage=='expert' and any(flag!=(n.startswith('expert.')) for n,_,flag in table): raise ValueError('Unexpected freeze mask')
        prefixes=('vlm.model.visual.','vlm.model.','expert.action_out_proj.','expert.action_in_proj.')
        self.params={}
        for prefix in prefixes:
            name=next(n for n,p in named.items() if n.startswith(prefix) and p.ndim>=2 and (prefix!='vlm.model.' or 'visual' not in n and 'projector' not in n))
            self.params[name]=named[name]
        self.initial=self.digests()
        write(self.out/'parameter-audit.json',dict(stage=self.stage,parameters=table,initial_sha256=self.initial,world_size=args.world_size))
    def digests(self):
        return {n:hashlib.sha256(p.detach().reshape(-1)[:65536].float().cpu().numpy().tobytes()).hexdigest() for n,p in self.params.items()}
    def on_step_end(self,args,state,control,**kwargs):
        if state.global_step==50: control.should_save=True
        if not state.is_world_process_zero: return
        if state.global_step<=5 or state.global_step%10==0:
            d={'step':state.global_step,'total':state.max_steps,'stage':self.stage,'timestamp':time.time(),'elapsed':time.time()-self.start}
            if state.global_step<=5:
                current=self.digests()
                d['changed_probes']=[n for n in current if self.initial[n]!=current[n]]
                if self.stage=='expert' and any(n.startswith('vlm.') for n in d['changed_probes']): raise ValueError('Frozen VLM changed')
                write(self.out/f'update-{state.global_step}.json',d)
            write(self.out/'progress.json',d)
    def on_log(self,args,state,control,logs=None,**kwargs):
        if state.is_world_process_zero and logs and 'loss' in logs:
            import math
            if not math.isfinite(logs['loss']): raise ValueError('Nonfinite training loss')
            with (self.out/'loss.jsonl').open('a') as f: f.write(json.dumps(dict(step=state.global_step,**logs))+'\n')
