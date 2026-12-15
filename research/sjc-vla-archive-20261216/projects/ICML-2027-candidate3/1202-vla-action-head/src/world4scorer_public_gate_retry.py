"""Import the pinned simulator in the parent before collecting the GPU gate replay."""

import fcntl

from tracking_geometry import activate_runtime
from world4scorer_public import EVIDENCE, ROOT
from world4scorer_public_control import run
from world4scorer_public_queue import full


if __name__ == "__main__":
    activate_runtime("v2.2", ROOT / "score-runtime")
    # The replay workers configure their own imports, while the parent launches the untouched author CLI.
    import navsim
    import nuplan

    run("gate", 12)
    with (EVIDENCE / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        full("c3-1202-world4scorer-16gate-replay-r1")
