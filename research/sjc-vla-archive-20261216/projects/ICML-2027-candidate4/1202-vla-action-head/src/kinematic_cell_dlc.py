"""Run real upper bounds and independent lower proofs over intact scene pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys


ROOT=Path('runtime/kinematic-cell')


def run(panel):
    if panel==2048:
        prior=json.loads((ROOT/'panel-512-result/complete.json').read_bytes())
        if prior['status']!='COMPLETE_INDEPENDENT_KINEMATIC_CELL_COMPARISON' or prior['panel']!=512:
            raise ValueError('Missing the registered 512-scene evidence')
        if prior['expansion_gate']['passed'] is not True:
            print('The registered tightened-geometry expansion threshold was missed.',flush=True)
            return
    groups=4 if panel==512 else 16
    common=['--panel',str(panel),'--groups',str(groups)]
    def call(script,*argv):
        subprocess.run([sys.executable,'-B','src/'+script+'.py',*argv],check=True)
    def part(i):
        options=[*common,'--group',str(i)]
        upper=ROOT/'upper'/f'panel-{panel}'/f'group-{i:02d}'
        lower=ROOT/'lower'/f'panel-{panel}'/f'group-{i:02d}'
        if not (upper/'complete.json').exists():
            call('kinematic_upper','run',*options,'--workers','8')
        if not (lower/'solve.json').exists():
            call('kinematic_cell_solve','solve',*options,'--workers','8')
        call('kinematic_cell_verify',*options)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(part,range(groups)))
    if not (ROOT/'upper'/f'panel-{panel}'/'complete.json').is_file():
        call('kinematic_upper','aggregate',*common)
    call('kinematic_cell_report',*common)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',type=int,choices=(512,2048))
    run(p.parse_args().panel)
