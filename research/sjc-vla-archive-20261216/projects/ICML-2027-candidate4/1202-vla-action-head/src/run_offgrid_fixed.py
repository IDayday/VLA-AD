"""Compare a policy's actual score to four geometric projections on the registered development panel."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

base = [sys.executable, "-u", "-B", "src/offgrid.py"]
source = "runtime/offgrid-tune"
subprocess.run(base + ["prepare", "--output", source], check=True)

def score(protocol):
    output = f"{source}-{protocol}"
    subprocess.run(base + ["score", "--input", source, "--output", output,
                           "--protocol", protocol, "--workers", "24"], check=True)
    return output

with ThreadPoolExecutor(2) as executor:
    v1, v2 = executor.map(score, ("v1", "v2"))
subprocess.run(base + ["summarize", "--input", source, "--v1", v1, "--v2", v2,
                       "--output", "records/offgrid-tune"], check=True)
