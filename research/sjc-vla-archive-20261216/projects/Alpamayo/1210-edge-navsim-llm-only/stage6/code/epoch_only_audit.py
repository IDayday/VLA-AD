"""Save on epoch boundaries, with the existing lease-protection exception."""
from formal_audit import at_epoch_end
from campaign_audit_v2 import CampaignAudit


class EpochOnlyAudit(CampaignAudit):
    def on_step_end(self,args,state,control,model,**kwargs):
        control=super().on_step_end(args,state,control,model=model,**kwargs)
        if not at_epoch_end(state) and not self.deadline_stop:
            control.should_save=False
        return control
