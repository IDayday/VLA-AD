"""NumPy reader for the offline subset. All selectors are conditional on the current frame."""

import json
from pathlib import Path
import numpy as np

DEFAULT = Path(__file__).resolve().parent / "private" / "navtrain8_pdms_v1"


class HighBank:
    def __init__(self, root=DEFAULT, split="train", intent="execution"):
        if split not in ("train", "val", "navtrain_all"):
            raise ValueError(split)
        if intent not in ("execution", "intent"):
            raise ValueError(intent)
        self.root = Path(root)
        self.mode = intent
        self.split = split
        self.info = json.loads((self.root / "READY.json").read_text())
        self.arrays = {}
        self.index = None
        active = np.diff(self.array("offset")) > 0
        if split != "navtrain_all":
            active &= self.array("split") == int(split == "val")
        self.rows = np.flatnonzero(active)

    def __getstate__(self):
        return dict(self.__dict__, arrays={}, index=None)

    def array(self, k):
        if k not in self.arrays:
            self.arrays[k] = np.load(self.root / (k + ".npy"), mmap_mode="r", allow_pickle=False)
        return self.arrays[k]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        if isinstance(key, str):
            if self.index is None:
                self.index = dict(zip(self.array("tokens")[self.rows], self.rows))
            i = self.index[key]
        else:
            i = self.rows[key]
        a, b = self.array("offset")[i : i + 2]
        return dict(
            token=str(self.array("tokens")[i]),
            row=int(i),
            label=self.array(self.mode)[a:b],
            weight=self.array("w_" + self.mode)[a:b],
            **{
                k: self.array(k)[a:b]
                for k in (
                    "plan",
                    "source_id",
                    "score",
                    "main",
                    "intent",
                    "execution",
                    "tier",
                    "kind",
                    "evidence",
                )
            },
        )

    def sample(self, key, rng, intent=None):
        d = self[key]
        w = d["weight"].astype(float)
        if intent is not None:
            w[d["label"] != intent] = 0
            if not w.any():
                return None
        w /= w.sum()
        j = rng.choice(len(w), p=w)
        soft = np.bincount(d["label"], weights=w, minlength=8)
        return dict(
            token=d["token"],
            row=d["row"],
            intent_distribution=soft,
            **{
                k: d[k][j]
                for k in (
                    "plan",
                    "source_id",
                    "score",
                    "label",
                    "main",
                    "intent",
                    "execution",
                    "kind",
                    "tier",
                    "evidence",
                )
            },
        )
