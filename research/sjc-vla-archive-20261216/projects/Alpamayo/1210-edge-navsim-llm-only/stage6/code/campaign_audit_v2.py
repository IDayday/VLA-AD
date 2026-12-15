"""Report public-pool progress and verify synchronized updates on the selected nodes."""
from pathlib import Path
import os
import sys
import torch
import torch.distributed as dist

from checkpoint_stage6 import WeightedAudit
from screen import retry,write

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"compute-pool"))
from poollib.monitor import progress


class CampaignAudit(WeightedAudit):
    def on_train_begin(self,args,state,control,**kwargs):
        self.probe_start=state.global_step
        return super().on_train_begin(args,state,control,**kwargs)

    def on_step_end(self,args,state,control,model,**kwargs):
        result=super().on_step_end(args,state,control,model=model,**kwargs)
        if state.global_step==self.probe_start+1 and dist.is_initialized():
            names=("vlm.model.language_model.layers.0.input_layernorm.weight",
                   "vlm.lm_head.weight","expert.action_out_proj.weight")
            parameters=dict(model.named_parameters())
            values=torch.cat([parameters[n].detach().reshape(-1)[:16].float() for n in names])
            high,low=values.clone(),values.clone()
            dist.all_reduce(high,op=dist.ReduceOp.MAX)
            dist.all_reduce(low,op=dist.ReduceOp.MIN)
            error=float((high-low).abs().max())
            if error!=0:
                raise ValueError(f"Model parameters diverged across ranks: {error}")
            if state.is_world_process_zero:
                retry(write,Path(args.output_dir)/f"synchronized-step-{state.global_step:05}.json",
                      dict(status="PASS",world_size=args.world_size,step=state.global_step,
                           tensor_probes=list(names),max_abs_difference=error))
        if args.local_process_index==0 and "COMPUTE_POOL_RUN_DIR" in os.environ:
            if state.global_step%10==0 or state.global_step==self.probe_start+1 or state.global_step==state.max_steps:
                progress(state.global_step,state.max_steps,"joint-sft")
        return result
