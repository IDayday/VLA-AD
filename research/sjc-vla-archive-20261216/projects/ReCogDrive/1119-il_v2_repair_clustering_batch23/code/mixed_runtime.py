"""Materialize the exact held-screen / full-refit conditional edits."""
from pathlib import Path
import pickle

import numpy as np

from operator_screen import apply_operator


class MixedBank:
    def __init__(self, receipt):
        self.payload = pickle.loads(Path(receipt["operator_entry"]["path"]).read_bytes())
        with np.load(receipt["library"]["path"], allow_pickle=False) as data:
            self.fixed = data["delta"].copy()
        self.slots = sorted(self.payload["operators"])

    def shifts(self, data):
        import torch
        z = torch.from_numpy(data["z"])
        mean = z[torch.from_numpy(data["mask"]).bool()].mean(0).numpy()
        result = self.fixed.copy()
        clipped = np.zeros(len(result), np.uint8)
        for slot in self.slots:
            operator, configuration = self.payload["operators"][slot]
            result[slot], clipped[slot] = apply_operator(
                operator, configuration, mean, self.payload["basis"], self.payload["D0"])
        assert np.isfinite(result).all() and not result[0].any()
        return result, clipped
