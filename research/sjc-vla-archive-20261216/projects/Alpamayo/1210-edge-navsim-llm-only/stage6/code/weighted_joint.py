"""Retain the accepted single-example objective and expose the applied weight for auditing."""
from partial_joint import PartialJointModel


class WeightedJointModel(PartialJointModel):
    def forward(self, tokenized_data, traj_data=None, labels_mask=None, sample_weight=None, **kwargs):
        if self.training and sample_weight is not None:
            if not hasattr(self, "pending_sample_weights"):
                self.pending_sample_weights = []
            self.pending_sample_weights.append(sample_weight.detach())
        return super().forward(tokenized_data,traj_data,labels_mask,sample_weight,**kwargs)
