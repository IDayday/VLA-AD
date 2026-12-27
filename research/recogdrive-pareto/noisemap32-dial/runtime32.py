"""Shared execution settings, independent of algorithm and learning-rate choices."""
import json
import os
from pathlib import Path
from io32 import retry_io


def settings():
    path = os.environ.get("R32_PROFILE")
    if path:
        return retry_io(lambda: json.loads(Path(path).read_text()))
    return dict(version="original",microbatch=int(os.environ.get("R32_MICROBATCH",2)),
                scoring_workers_per_rank=4,io_threads_per_rank=2,
                reuse_gpu_inputs=False,packed_gradients=False,graph_replay=False)
