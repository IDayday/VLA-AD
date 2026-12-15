"""Run new review-stage work on the user's remaining admitted DLC only."""
import json
import os
from pathlib import Path
import socket
import sys

JOB="dlcapsaa397jh5ti"
host=socket.gethostname()
marker=Path("/dev/shm/icml2027-sparse-feedback-1201-admitted")
binding=json.loads(marker.read_bytes())
if (not host.startswith(JOB+"-") or binding.get("job")!=JOB or binding.get("hostname")!=host
        or any(os.environ[key]!=JOB for key in ("PAI_JOB_ID","DLC_JOB_ID") if os.environ.get(key))):
    raise SystemExit("The current container is not the single authorized worker")
os.execvp(sys.argv[1],sys.argv[1:])
