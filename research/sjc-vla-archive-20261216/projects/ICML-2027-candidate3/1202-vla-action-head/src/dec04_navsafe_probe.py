"""Inspect the assigned DLC pod for the exact NavSafe renderer and scene mount."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import socket
import subprocess
from dec04_node import NODE,OUT,require_pod


def main():
    require_pod()
    ref="nvcr.io/nvidia/nre/nre-ga:26.04"
    binary=shutil.which("docker")
    finding="docker_client_absent"
    if binary:
        try:
            q=subprocess.run([binary,"image","inspect",ref,"--format","{{.Id}}"],capture_output=True,text=True,timeout=12)
            text=q.stderr.lower()
            finding=("present" if q.returncode==0 else "exact_image_absent" if "no such" in text else "daemon_unavailable")
        except subprocess.TimeoutExpired:
            finding="bounded_query_timed_out"
    processes=[]
    for p in Path("/proc").glob("[0-9]*/comm"):
        try: name=p.read_text().strip()
        except OSError:continue
        if name.lower() in {"nre","kit","nre-server","nurec","nurec-server"}:
            processes.append(name)
    dataset=Path("/mnt/data/NavSafe")
    doc={"status":"OBSERVED","utc":datetime.now(timezone.utc).isoformat(),"node":socket.gethostname(),
         "scene_paths":{s:(dataset/s).is_dir() for s in ("full_test","asset","gait_bank")},
         "accelerator_devices":{"nvidia":len(list(Path("/dev").glob("nvidia[0-9]*"))),
                                "ppu":len(list(Path("/dev").glob("alixpu_ppu[0-9]*")))},
         "required_image":ref,"docker_query":finding,"local_renderer_process_names":processes,
         "scope":"local exact image, matching process names, scene-data mount on the assigned pod; remote endpoints are outside this inventory"}
    if doc["node"]!=NODE:raise ValueError("Unexpected pod")
    (OUT/"navsafe-renderer-pod.json").write_text(json.dumps(doc,indent=2)+"\n")
    print(json.dumps(doc),flush=True)


if __name__=="__main__":
    main()
