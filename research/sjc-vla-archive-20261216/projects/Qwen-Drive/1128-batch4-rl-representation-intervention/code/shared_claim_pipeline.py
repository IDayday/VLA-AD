"""Resume the accepted inference path with CPFS-wide scene and score claims."""
from pathlib import Path
import signal
import sys
from unittest.mock import patch

import optimized_pipeline
import pipeline
from cpfs_claims import cpu_score, exclusive


def stop_lane(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    if sys.argv[1] == "gpu":
        signal.signal(signal.SIGTERM, stop_lane)
    with (
        patch.object(optimized_pipeline, "SCRIPT", Path(__file__).resolve()),
        patch.object(pipeline, "exclusive", exclusive),
        patch.object(pipeline, "cpu_score", cpu_score),
    ):
        optimized_pipeline.main()
