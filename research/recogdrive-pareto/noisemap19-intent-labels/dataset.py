"""Lazy, read-only label access. Contains future information for offline supervision only."""
from pathlib import Path
import os, json
import numpy as np

CONTINUOUS = (
    "D_m",
    "mean_yaw_deg",
    "step_change_m",
    "s1_m",
    "s2_m",
    "s3_m",
    "s4_m",
    "s2_minus_half_s4_m",
    "end_lateral_m",
    "end_yaw_deg",
)
SPLITS = ("train", "cal", "eval", "unmapped")


class IntentBank:
    def __init__(self, root=None):
        self.root = Path(root or os.environ["LABEL_ROOT"])
        marker = json.loads((self.root / "COMPLETE.json").read_bytes())
        if marker.get("schema") != "navtrain-intent-8-v1" or not marker.get("complete"):
            raise ValueError("unfinished catalog")
        self.arrays = {}

    def array(self, key):
        if key not in self.arrays:
            self.arrays[key] = np.load(
                self.root / (key + ".npy"), mmap_mode="r", allow_pickle=False
            )
        return self.arrays[key]

    def scenes(self, split="train"):
        return np.flatnonzero(self.array("split") == SPLITS.index(split))

    def frame(self, i, split="train", view="execution", token=None):
        if not 0 <= i < len(self.array("split")) or self.array("split")[
            i
        ] != SPLITS.index(split):
            raise ValueError("row does not belong to requested fold")
        if token is not None and token != self.array("tokens")[i]:
            raise ValueError("scene mismatch")
        a, b = self.array("offset")[i : i + 2]
        g = self.array("group")[a:b]
        key = {
            "execution": "selected",
            "strict_map": "primary",
            "audit_map": "v2",
            "audit_shape": "shape",
        }[view]
        y = self.array(key)[g]
        active = (y >= 0) & (self.array("mask")[g] == 0)
        if view.startswith("audit_"):
            # Diagnostic views must not silently enter the training sampler.
            return dict(
                group=g,
                label=y,
                return_flags=self.array("mask")[g],
                tier=self.array("tier")[g],
                sources=self.array("sources")[g],
                continuous=self.array("continuous")[g],
            )
        if split == "unmapped":
            raise ValueError("not assigned to a training/evaluation fold")
        g = g[active]
        y = y[active]
        bins = {int(k): np.flatnonzero(y == k) for k in np.unique(y)}
        return dict(
            group=g,
            p=self.array("plan")[g],
            labels=y,
            bins=bins,
            ids=np.arange(len(g)),
            support=np.isin(np.arange(8), list(bins)),
            continuous=self.array("continuous")[g],
        )

    def draw(self, i, rng, epoch, order, token=None, view="execution"):
        if view not in ("execution", "strict_map") or epoch < 0:
            raise ValueError("invalid training request")
        r = self.frame(i, "train", view, token)
        if not r["bins"]:
            return None
        if sorted(order) != sorted(r["bins"]):
            raise ValueError("provide one permutation of supported classes")
        k = int(order[epoch % len(order)])
        j = rng.choice(r["bins"][k])
        return r["p"][j], k, r["continuous"][j]

    def execution(self, i, split="train", token=None):
        """Read scores, executed attributes and approved group IDs in original archive order."""
        r = self.frame(i, split, "execution", token)
        with np.load(
            self.root / "execution" / f"{i//128*128:06d}.npz", allow_pickle=False
        ) as z:
            a, b = z["offset"][i % 128 : i % 128 + 2]
            keep = np.flatnonzero(z["kept"][a:b]) + a
            out = {
                k: z[k][keep]
                for k in (
                    "group",
                    "source",
                    "slot",
                    "score",
                    "continuous",
                    "executed",
                    "track",
                )
            }
        assert np.array_equal(np.sort(out["group"]), r["group"])
        assert np.array_equal(self.array("selected")[out["group"]], out["executed"])
        return out
