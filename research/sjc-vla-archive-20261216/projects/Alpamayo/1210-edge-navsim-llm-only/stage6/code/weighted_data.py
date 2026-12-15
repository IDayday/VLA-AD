"""Apply fixed source weights, normalized over each actual global optimizer batch."""
import numpy as np

from mixed_data import MixedDataset


class WeightedDataset(MixedDataset):
    def __init__(self, *args, **kwargs):
        if kwargs.get("pdm_epoch", False):
            raise ValueError("The selected roster must be traversed once per epoch")
        super().__init__(*args, **kwargs)

    def set_epoch(self, epoch):
        super().set_epoch(epoch)
        raw = np.array([0.5 if self.rows[i][0] == "simscale4" else 1.0 for i in self.order],
                       dtype=np.float64)
        padded = np.pad(raw, (0, len(self) - len(raw)))
        sums = padded.reshape(-1, self.batch).sum(axis=1)
        if (sums <= 0).any():
            raise ValueError("An optimizer batch contains no training samples")
        self.normalized_weights = (padded.reshape(-1, self.batch) * self.batch / sums[:, None]).ravel()
        self.raw_weight_sums = sums

    def row_at(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        source = self.rows[self.order[index if index < len(self.order) else 0]]
        return source, float(self.normalized_weights[index])
