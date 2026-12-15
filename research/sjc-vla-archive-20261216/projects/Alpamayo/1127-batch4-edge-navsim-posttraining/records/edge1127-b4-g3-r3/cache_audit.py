from audit_training import Audit,write
from pathlib import Path

class CacheAudit(Audit):
    def on_train_begin(self,args,state,control,model,**kwargs):
        if state.global_step!=50:
            raise RuntimeError(f'Expected to resume from step 50, got {state.global_step}')
        super().on_train_begin(args,state,control,model,**kwargs)
        if state.is_world_process_zero:
            write(Path(args.output_dir)/'resume.json',dict(step=state.global_step,total=state.max_steps,world_size=args.world_size,stage=model.training_stage,checkpoint=args.resume_from_checkpoint))
    def on_step_end(self,args,state,control,**kwargs):
        super().on_step_end(args,state,control,**kwargs)
        if state.global_step==100: control.should_save=True
        if state.global_step in (51,52) and state.is_world_process_zero:
            changed=[n for n,d in self.digests().items() if self.initial[n]!=d]
            if not changed or (self.stage=='expert' and any(n.startswith('vlm.') for n in changed)): raise ValueError(changed)
            write(self.out/f'update-{state.global_step}.json',dict(step=state.global_step,stage=self.stage,changed_probes=changed))
