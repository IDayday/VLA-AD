"""Bounded readers for the frozen ReCogDrive conditions and NAVSIM supervision."""
from bisect import bisect_right
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


TASK = Path(__file__).resolve().parents[1]
RECOG = Path("/mnt/workspace/ReCogDrive")
NAVSIM_INDEX = RECOG / "1115-cold_start_posttraining_comparison_batch22/manifests/DATA_V2.json"
NAVHARD_INDEX = RECOG / "1102-navsim_v2_epdms_evaluation/resources/NAVHARD_CASES.json"
SPLITS = {"TRAIN", "TUNE", "TEST", "NAVHARD"}
SUPERVISED = {"TRAIN", "TUNE"}
FORMAT = 1


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def decode_hidden(array):
    tensor = torch.from_numpy(np.array(array, copy=True))
    return tensor.view(torch.bfloat16).float() if tensor.dtype == torch.uint16 else tensor


def collate_vla(rows):
    """Stack tensors and preserve token identity in the original item order."""
    batch = {
        "token": [row["token"] for row in rows],
        "index": torch.tensor([row["index"] for row in rows], dtype=torch.int64),
    }
    for key in ("z", "mask", "aux", "gt"):
        if key in rows[0]:
            batch[key] = torch.stack([row[key] for row in rows])
    return batch


class PackedVLA(Dataset):
    """One split, backed by per-chunk read-only memory maps.

    With allow_partial, a dataset snapshots the chunks committed when it is
    instantiated. Instantiate a fresh dataset to read newly completed chunks.
    """

    def __init__(self, root, split, *, allow_partial=False):
        self.root = Path(root)
        self.split = split.upper()
        if self.split not in SPLITS:
            raise ValueError(f"Unknown split {split}")
        split_dir = self.root / self.split
        plan = read_json(split_dir / "plan.json")
        if plan["format"] != FORMAT or plan["split"] != self.split:
            raise ValueError(f"Unexpected dataset format in {split_dir}")
        self.feature_shape = (plan["tokens"], plan["width"])
        self.chunks = []
        self.ends = [0]
        self._loaded = None
        for item in plan["chunks"]:
            folder = split_dir / item["name"]
            receipt_path = folder / "complete.json"
            if not receipt_path.is_file():
                if allow_partial:
                    continue
                raise FileNotFoundError(f"Missing committed feature chunk: {folder}")
            receipt = read_json(receipt_path)
            if receipt["plan_sha256"] != item["sha256"] or receipt["count"] != item["count"]:
                raise ValueError(f"Feature chunk does not match the plan: {folder}")
            self.chunks.append((folder, receipt))
            self.ends.append(self.ends[-1] + item["count"])
        if not self.chunks:
            raise ValueError(f"No feature chunks are ready for {self.split}: {split_dir}")

    def __len__(self):
        return self.ends[-1]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_loaded"] = None
        return state

    def __getitem__(self, item):
        if item < 0:
            item += len(self)
        if not 0 <= item < len(self):
            raise IndexError(item)
        chunk = bisect_right(self.ends, item) - 1
        offset = item - self.ends[chunk]
        if self._loaded is None or self._loaded[0] != chunk:
            folder, receipt = self.chunks[chunk]
            index = np.load(folder / "index.npy", mmap_mode="r", allow_pickle=False)
            token = np.load(folder / "token.npy", mmap_mode="r", allow_pickle=False)
            keys = ["z", "mask", "aux"] + (["gt"] if self.split in SUPERVISED else [])
            arrays = {key: np.load(folder / f"{key}.npy", mmap_mode="r", allow_pickle=False) for key in keys}
            expected = {
                "z": (receipt["count"], *self.feature_shape),
                "mask": (receipt["count"], self.feature_shape[0]),
                "aux": (receipt["count"], 24),
                "gt": (receipt["count"], 8, 3),
            }
            if any(array.shape != expected[key] for key, array in arrays.items()):
                raise ValueError(f"Unexpected feature array shape in {folder}")
            self._loaded = (chunk, index, token, arrays)
        _, index, token, arrays = self._loaded
        return {
            "index": int(index[offset]),
            "token": token[offset].decode("ascii"),
            "z": decode_hidden(arrays["z"][offset]),
            **{key: torch.from_numpy(np.array(values[offset], copy=True))
               for key, values in arrays.items() if key != "z"},
        }
