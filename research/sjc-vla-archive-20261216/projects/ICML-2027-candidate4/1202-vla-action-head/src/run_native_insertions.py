"""Dispatch all predeclared native insertion diagnostics under one isolated CPU allocation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

def run(item):
    head,k=item
    dest=Path(f"runtime/native_counterexamples_{head}{k}")
    if dest.exists():raise FileExistsError(dest)
    subprocess.run([sys.executable,"-u","-B","src/native_counterexamples.py","--head",head,
                    "--bank",str(k),"--out",str(dest)],check=True)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(run,[("main",256),("main",64),("transfer",256),("transfer",64)]))
