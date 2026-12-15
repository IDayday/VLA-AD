"""Wait for a dynamic task manifest, then use the existing public watcher."""
from pathlib import Path
import argparse
import json
import os
import time

def main(path):
    path=Path(path)
    while True:
        try:
            record=json.loads(path.read_text())
            if record.get('group') and record.get('tasks'):break
        except (FileNotFoundError,json.JSONDecodeError):pass
        time.sleep(10)
    os.execv('/mnt/workspace/compute-pool/bin/pool',[
        '/mnt/workspace/compute-pool/bin/pool','watch','--group',record['group']])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);main(p.parse_args().manifest)
