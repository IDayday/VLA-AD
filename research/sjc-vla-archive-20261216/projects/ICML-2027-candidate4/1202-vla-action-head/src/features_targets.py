"""Auditable read-only access to the historical supervised TRAIN state and labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from features_data import NAVSIM_INDEX, RECOG, read_json


ROOT = RECOG / "1115-cold_start_posttraining_comparison_batch22/cold_start/B22-SFT-NAT/formal"


class HistoricalTrainTargets:
    def __init__(self):
        self.metadata = read_json(NAVSIM_INDEX)
        self.indices = np.asarray(self.metadata["indices"]["TRAIN"], dtype=np.int64)
        self.allowed = np.zeros(len(self.metadata["rows"]), dtype=np.bool_)
        self.allowed[self.indices] = True
        self.complete = read_json(ROOT / "COMPLETE.json")
        if self.complete["world"] != 32 or self.complete["scenes"] != 103288:
            raise ValueError("Unexpected historical B22 scope")
        self.mapping = np.load(ROOT / "mapping.npy", mmap_mode="r", allow_pickle=False)
        if self.mapping.shape != (len(self.allowed), 2) or self.mapping.dtype != np.int64:
            raise ValueError("Unexpected historical B22 mapping")
        self.arrays = {}

    def rank(self, rank):
        if rank not in self.arrays:
            path = ROOT / f"rank{rank:03d}"
            proof = read_json(path / "COMPLETE.json")
            index = np.asarray(proof["indices"], dtype=np.int64)
            aux = np.load(path / "aux.npy", mmap_mode="r", allow_pickle=False)
            label = np.load(path / "GT.npy", mmap_mode="r", allow_pickle=False)
            if (proof["rank"] != rank or aux.shape != (len(index), 24) or label.shape != (len(index), 8, 3)
                    or aux.dtype != np.float32 or label.dtype != np.float32):
                raise ValueError(f"Unexpected historical B22 shard {path}")
            self.arrays[rank] = (index, aux, label)
        return self.arrays[rank]

    def batch(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or (indices < 0).any() or (indices >= len(self.allowed)).any():
            raise ValueError("Expected one-dimensional frozen TRAIN indices")
        if not self.allowed[indices].all():
            raise ValueError("Historical supervised GT retrieval is restricted to TRAIN")
        locations = self.mapping[indices]
        aux = np.empty((len(indices), 24), np.float32)
        gt = np.empty((len(indices), 8, 3), np.float32)
        for rank in np.unique(locations[:, 0]):
            if rank < 0:
                raise ValueError("Missing historical B22 TRAIN index")
            selected = locations[:, 0] == rank
            offset = locations[selected, 1]
            expected, state, label = self.rank(rank)
            if not np.array_equal(expected[offset], indices[selected]):
                raise ValueError(f"Unexpected index order in rank {rank}")
            aux[selected], gt[selected] = state[offset], label[offset]
        return {"index": indices, "aux": aux, "gt": gt}

    def verify(self):
        tune = np.asarray(self.metadata["indices"]["TUNE"], dtype=np.int64)
        test = np.asarray(self.metadata["indices"]["TEST"], dtype=np.int64)
        for rank in range(self.complete["world"]):
            index, _, label = self.rank(rank)
            expected = np.column_stack((np.full(len(index), rank, np.int64), np.arange(len(index))))
            if not np.array_equal(self.mapping[index], expected):
                raise ValueError(f"Historical B22 rank inversion failed: {rank}")
            if np.any(label[~self.allowed[index]]):
                raise ValueError(f"Unexpected non-TRAIN GT payload: {rank}")
        if ((self.mapping[tune, 0] < 0).any() or (self.mapping[self.indices, 0] < 0).any()
                or (self.mapping[test] != -1).any()):
            raise ValueError("Historical B22 scope did not match frozen split")
        batch = self.batch(self.indices[:2])
        return {
            "root": str(ROOT), "source_index": str(NAVSIM_INDEX), "ranks": 32,
            "train_supervised": len(self.indices), "tune_aux_only": len(tune), "test_absent": len(test),
            "two_real_train_indices": batch["index"].tolist(),
            "finite_train_example": bool(np.isfinite(batch["aux"]).all() and np.isfinite(batch["gt"]).all()),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(HistoricalTrainTargets().verify(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
