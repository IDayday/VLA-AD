"""Restrict the queue entry to the sole authorized existing DLC worker."""
import json
import os
from pathlib import Path
import socket
import sys

JOB='dlcapsaa397jh5ti'
HOST=JOB+'-master-0'
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT.parent/'1201-submission-study'
MARKER=Path('/dev/shm/icml2027-sparse-feedback-1201-admitted')

if socket.gethostname()!=HOST or {os.environ[k] for k in ('PAI_JOB_ID','DLC_JOB_ID') if os.environ.get(k)}-{JOB}:
    raise SystemExit('Outside the sole authorized node')
if json.loads(MARKER.read_bytes())!={'job':JOB,'hostname':HOST,'task':str(OLD)}:
    raise SystemExit('Incorrect node-local study admission marker')
if not any(line.split()[1:3]==['/dev/shm','tmpfs'] for line in Path('/proc/self/mounts').read_text().splitlines()):
    raise SystemExit('The admission marker must be on tmpfs')
print(json.dumps(dict(job=JOB,host=HOST,python=sys.version)),flush=True)
os.execv(sys.executable,[sys.executable,'-I','-B',str(ROOT/'src/gap_axis/gap_axis.py'),
                         '--data',str(OLD/'reproduction/data/formal'),'--split','confirmation',
                         '--output',str(ROOT/'results/gap-axis/confirmation'), '--workers','4'])
