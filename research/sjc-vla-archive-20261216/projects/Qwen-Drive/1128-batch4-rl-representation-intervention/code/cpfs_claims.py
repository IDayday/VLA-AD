"""Use shared directory creation for cross-node claims on CPFS."""
from contextlib import contextmanager
import errno
import json
import os
import time
from unittest.mock import patch

import pipeline


@contextmanager
def exclusive(path, *, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    claim = path.with_name(f".{path.name}.v4.claim")
    while True:
        try:
            claim.mkdir()
        except FileExistsError:
            if not wait:
                raise BlockingIOError(errno.EAGAIN, "A worker holds this CPFS claim", str(claim)) from None
            time.sleep(.25)
        else:
            break
    owner = claim/"owner.json"
    try:
        owner.write_text(json.dumps({"pid":os.getpid(), "node":os.environ["COMPUTE_POOL_NODE"],
                                     "task":os.environ["COMPUTE_POOL_TASK"]}))
        yield
    finally:
        owner.unlink(missing_ok=True)
        claim.rmdir()


native_score = pipeline.cpu_score


def cpu_score(*args):
    """Spawned scoring workers each install the same cross-node claim protocol."""
    with patch.object(pipeline, "exclusive", exclusive):
        return native_score(*args)
