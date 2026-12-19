"""NumPy-only access to a sealed NavTrain intent bank. Training does not need any private parent bank."""

from pathlib import Path
import numpy as np
import json

NAMES = ("停车或慢行", "匀速巡航", "加速", "减速", "左变道", "左转", "右变道", "右转")
KINDS = {
    1: "v2_strict",
    2: "v2_conditional",
    3: "targets32",
    4: "drivesta_pool",
    5: "log_gt",
    6: "gt_arc_or_brake",
    7: "curvature_refine",
}
SPLIT = {"train": 0, "cal": 1, "eval": 2, "unassigned": 3}
ROOT = Path(__file__).resolve().parent / "private" / "navtrain8_v1"


class NavTrain8:
    def __init__(self, root=ROOT, split="train", quality="complete"):
        self.root = Path(root)
        if split not in (*SPLIT, "navtrain_all"):
            raise ValueError(split)
        if quality not in ("complete", "strict_v2", "filtered", "motion", "five"):
            raise ValueError(quality)
        self.split = split
        self.quality = quality
        self.metadata = json.loads((self.root / "READY.json").read_text())
        self._dict = {}
        self.rows = (
            np.arange(len(self.array("tokens")))
            if split == "navtrain_all"
            else np.flatnonzero(self.array("split") == SPLIT[split])
        )
        self.index = None

    def array(self, key):
        if key in ("motion", "five") and key not in self._dict:
            aux = self.array("aux")
            mask = aux < 0
            with np.load(self.root / "details.npz") as d:
                valid = d["physical"] & d["follow"]
                if key == "five":
                    valid &= (d["score"][:, [0, 1, 3, 4, 5]] >= 0.999999).all(1)
            pending = ~mask
            mask[pending] = valid[aux[pending]]
            mask.flags.writeable = False
            self._dict[key] = mask
        if key not in self._dict:
            self._dict[key] = np.load(self.root / (key + ".npy"), mmap_mode="r", allow_pickle=False)
        return self._dict[key]

    def __getstate__(self):
        return dict(self.__dict__, _dict={}, index=None)

    def __len__(self):
        return len(self.rows)

    def _scene(self, item):
        if isinstance(item, str):
            if self.index is None:
                self.index = {str(t): int(i) for i, t in zip(self.rows, self.array("tokens")[self.rows])}
            return self.index[item]
        return int(self.rows[item])

    def __getitem__(self, item):
        i = self._scene(item)
        a, b = self.array("offset")[i : i + 2]
        ids = np.arange(a, b)
        if self.quality == "strict_v2":
            ids = ids[self.array("kind")[ids] == 1]
        if self.quality in ("filtered", "motion", "five"):
            ids = ids[self.array(self.quality)[ids]]
        y = self.array("intent")[ids]
        return dict(
            token=str(self.array("tokens")[i]),
            row=i,
            index=ids,
            classes=np.unique(y),
            **{
                k: self.array(k)[ids]
                for k in ("plan", "intent", "pace", "kind", "evidence", "filtered", "aux", "parent", "tier")
            },
        )

    def pair(self, item):
        if self.quality != "complete":
            raise ValueError("Precomputed pairs use the complete view only")
        i = self._scene(item)
        idx = self.array("pair")[i]
        if idx[0] < 0:
            return None
        return dict(
            index=idx, **{k: self.array(k)[idx] for k in ("plan", "intent", "kind", "evidence", "filtered")}
        )

    def sample(self, item, rng, intent=None):
        # Uniform class, then uniform label within that class. Do not bias toward densely sampled modes.
        s = self[item]
        if not len(s["index"]):
            return None
        y = rng.choice(s["classes"]) if intent is None else intent
        ix = np.flatnonzero(s["intent"] == y)
        if not len(ix):
            return None
        j = rng.choice(ix)
        return {k: s[k][j] for k in ("index", "plan", "intent", "kind", "evidence", "filtered")}
