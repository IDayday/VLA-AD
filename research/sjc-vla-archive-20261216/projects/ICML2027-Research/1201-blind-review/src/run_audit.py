from pathlib import Path
import subprocess
import sys

r=Path(__file__).resolve().parents[1]
base=r.parent/"1201-submission-study/reproduction"
for name,extra in (("matched_order",["--workers","6"]),("headroom",[])):
    target=r/"results"/(name+".json")
    subprocess.run([sys.executable,"-I","-B",str(r/"revision"/(name+".py")),
                    "--bundle",str(base),"--output",str(target),*extra],cwd=r,check=True)
