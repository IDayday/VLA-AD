"""Exact prior G5 recall for unchanged original spherical experts."""
from pathlib import Path

import numpy as np

from b21_common_v1 import ROOT, read


class SphericalFeedback:
    def __init__(self, cfg):
        self.bank = None
        self.fixed = None
        self.original = None
        m = read(cfg["bank"])
        p = m.get("source_bank")
        if p is not None:
            prior = read(p["path"])
            if prior["name"]=="spherical_k32":
                native = read(ROOT/"feedback/spherical_k32/reused_s0_oracle_v1/COMPLETE.json")
                self.original = Path(native["original_five_noise_feedback_ref"]["path"])
                with np.load(prior["library"]["path"],allow_pickle=False) as file:
                    self.fixed = file["delta"].copy()
                self.bank = prior["name"]

    def matches(self,slot,delta):
        return self.fixed is not None and np.array_equal(delta,self.fixed[slot])

    def record(self,case,slot,delta):
        if not self.matches(slot,delta):
            return None
        source = self.original.parents[3]/"formal/cases"/case["token"]/"COMPLETE.json"
        stored = read(source)
        assert stored["index"]==case["global_index"] and stored["token"]==case["token"]
        assert stored["doses"][0]==1. and stored["population"]==case["population"]
        with np.load(stored["arrays"]["path"],allow_pickle=False) as z:
            assert np.array_equal(z["delta"][0,slot],delta)
            states,terms,trajectories=(z[k][0,slot,1:].copy() for k in ("states","terms","trajectories"))
        return float(stored["start_time"]),states,terms,trajectories
