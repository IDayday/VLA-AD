"""Use the established scoring and checks with finer inference assignments."""
from pathlib import Path
import signal
import sys
from unittest.mock import patch

import launch_eight
import optimized_pipeline
import pipeline
from cpfs_claims import cpu_score, exclusive
from shared_claim_pipeline import stop_lane
from tail_worker import gpu_worker

ENTRY = Path(__file__).resolve()


def main():
    if sys.argv[1] == "eight":
        native_start = launch_eight.start

        def start(program, *args):
            if program == "shared_claim_pipeline.py":
                program = ENTRY.name
            return native_start(program, *args)

        with patch.object(launch_eight, "start", start):
            launch_eight.launch(sys.argv[2])
        return
    if sys.argv[1] == "gpu":
        signal.signal(signal.SIGTERM, stop_lane)
    with (
        patch.object(optimized_pipeline, "SCRIPT", ENTRY),
        patch.object(pipeline, "exclusive", exclusive),
        patch.object(pipeline, "cpu_score", cpu_score),
        patch.object(pipeline, "gpu_worker", gpu_worker),
    ):
        optimized_pipeline.main()


if __name__ == "__main__":
    main()
