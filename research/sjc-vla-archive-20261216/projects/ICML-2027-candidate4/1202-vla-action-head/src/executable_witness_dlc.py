"""Run solve and independent verification on each complete TRAIN pair shard."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys


def main(panel):
    root = Path('runtime/executable-witness')
    if panel == 2048:
        pilot = json.loads((root/'panel-512/summary-verified.json').read_bytes())
        gate = pilot['expansion_gate']
        if gate['passed'] is not True:
            print('The signed 512-scene gate stopped expansion.', gate, flush=True)
            return
    groups = 4 if panel == 512 else 16
    def part(group):
        options = ['--panel',str(panel),'--groups',str(groups),'--group',str(group)]
        subprocess.run([sys.executable,'-B','src/executable_witness.py',*options,'--workers','8'],check=True)
        subprocess.run([sys.executable,'-B','src/executable_witness_verify.py','verify',*options],check=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(part, range(groups)))
    subprocess.run([sys.executable,'-B','src/executable_witness_verify.py','aggregate',
                    '--panel',str(panel),'--groups',str(groups)],check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', type=int, choices=(512,2048))
    main(p.parse_args().panel)
