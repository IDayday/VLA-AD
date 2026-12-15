"""Compare all saved visual weights against the BF16-to-FP32 release load."""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct

import numpy as np


PREFIXES = ("vlm.model.visual.", "vlm.model.projector.")


def index(folder):
    result = {}
    for file in sorted(folder.glob("*.safetensors")):
        with file.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(size))
        for name, value in header.items():
            if name.startswith(PREFIXES):
                start, end = value["data_offsets"]
                if name in result:
                    raise ValueError(f"Duplicate frozen tensor {name}")
                result[name] = (file, size + 8 + start, end - start, value["dtype"], value["shape"])
    return result


def verify(release, checkpoint):
    reference = index(release)
    saved = index(checkpoint)
    if not reference or reference.keys() != saved.keys():
        raise ValueError("The visual tensor names differ from the released model")
    counts = Counter()
    for name, (original, start, size, dtype, shape) in reference.items():
        new, new_start, new_size, new_dtype, new_shape = saved[name]
        if (dtype, new_dtype) != ("BF16", "F32") or size * 2 != new_size or shape != new_shape:
            raise ValueError(f"Unexpected storage for {name}")
        with original.open("rb") as before, new.open("rb") as after:
            before.seek(start)
            after.seek(new_start)
            for offset in range(0, size, 2 << 20):
                length = min(2 << 20, size - offset)
                old_raw = before.read(length)
                new_raw = after.read(length * 2)
                if len(old_raw) != length or len(new_raw) != length * 2:
                    raise ValueError(f"Frozen tensor {name} is truncated")
                old = np.frombuffer(old_raw, dtype="<u2").astype("<u4") << 16
                new = np.frombuffer(new_raw, dtype="<u4")
                if not np.array_equal(old, new):
                    raise ValueError(f"Frozen tensor changed: {name}")
        counts[next(prefix for prefix in PREFIXES if name.startswith(prefix))] += 1
    return {"status": "PASS", "checkpoint": str(checkpoint), "frozen_tensors": dict(counts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    print(json.dumps(verify(project / "public/models/Alpamayo2-Edge", args.checkpoint)), flush=True)
