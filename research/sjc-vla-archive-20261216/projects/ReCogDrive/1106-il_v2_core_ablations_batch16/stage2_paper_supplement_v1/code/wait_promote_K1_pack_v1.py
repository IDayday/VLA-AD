"""Prepare the already-declared K1 full feedback as soon as CAL refit lands."""
from pathlib import Path
import fcntl
import os
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]

def main():
    assert socket.gethostname().startswith('dsw-') and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    while not (ROOT/'libraries/S203_ALLTRAIN_PACK6/COMPLETE.json').exists():time.sleep(30)
    lock=ROOT/'runtime/DSW_SINGLE_GPU.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        subprocess.run([sys.executable,'-u','-B',ROOT/'code/promote_strong_K1_pack_v1.py'],check=True)
        fcntl.flock(handle,fcntl.LOCK_UN)
    print('STRONG_K1_FULL_PACK_READY_AND_PROMOTED',flush=True)

if __name__=='__main__':main()
