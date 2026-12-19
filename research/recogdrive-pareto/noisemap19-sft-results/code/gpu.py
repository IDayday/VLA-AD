"""Sampler for two independent eight-device slots on the same node."""
from pathlib import Path
import time, json, subprocess, sys, os

root = Path(os.environ["P1"]) / "formal"
log = Path(sys.argv[1])
while True:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        )
        v = sorted(
            [list(map(float, row.split(","))) for row in out.strip().splitlines()]
        )
        assert len(v) == 16
        with log.open("a") as f:
            print(
                json.dumps(
                    dict(sec=time.time(), mem=[q[1] for q in v], util=[q[2] for q in v])
                ),
                file=f,
            )
    except Exception as ex:
        print(str(ex)[:100], flush=True)
    time.sleep(8)
