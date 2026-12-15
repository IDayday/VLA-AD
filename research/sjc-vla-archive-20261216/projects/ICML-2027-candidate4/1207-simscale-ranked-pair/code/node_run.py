"""Bind execution in this task pack to the exact 16-device Project DLC admission."""
import json
import os
from pathlib import Path
import socket
import sys

home=Path(__file__).resolve().parents[1]
old=home.parent/"1202-vla-action-head"
operation, job, program, *argv=sys.argv[1:]
expected=socket.gethostname()
stamp=old/"records/dlc-rotation-dec07/admission"/job/"admission-ready.json"
if (operation!="run" or expected!=job+"-master-0" or
        Path("/dev/shm/icml-candidate4-1202-dec07",job).read_text().strip()!=job or
        os.environ.get("COMPUTE_POOL_NODE")!=expected or
        not os.environ.get("COMPUTE_POOL_TASK","").startswith("c4-dec07-")):
    raise ValueError("Invalid call for the explicit replacement DLC")
a=json.loads(stamp.read_bytes())
if a["job"]!=job or a["status"]!="ADMITTED_REAL_16":
    raise ValueError("Missing accepted physical device identity")
target=Path(program).resolve()
if not target.is_file() or not target.is_relative_to(home/"code"):
    raise ValueError("Only execute a signed task-pack program")
cmd=["/bin/bash",str(target)] if target.suffix==".sh" else [sys.executable,"-Bu",str(target)]
os.execvp(cmd[0],[*cmd,*argv])
