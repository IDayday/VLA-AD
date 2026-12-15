"""Switch unclaimed NavSafe shards to the qualified two-stream worker."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


POOL = Path('/mnt/workspace/compute-pool/pools/main')
ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT/'runtime/navsafe_senior_ppu/runs/formal-s0-v1'
GATE = ROOT/'runtime/navsafe_senior_ppu/runs/engineering-concurrency-dlc-v1/gate/complete.json'
ARCHIVE = ROOT/'records/navsafe-s0-two-lane-transition'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    gate = json.loads(GATE.read_bytes())
    freeze = FORMAL/'freeze.json'
    if (gate['status'] != 'PASS_DLC_CONCURRENCY_2' or not gate['same_per_step_and_closed_loop_exact']
            or gate['freeze_sha256'] != digest(freeze) or gate['throughput_speedup'] < 1.15
            or len(gate['physical_cards']) != 16 or len(gate['outcomes']) != 32):
        raise ValueError('Production launch requires exact validation on all 16 cards')
    src = ['src/navsafe_team_final.py','src/navsafe_team_concurrency.py',str(freeze),str(GATE)]
    code = [v for path in src for v in ('--code',path)]
    original = [f'c4-1202-navsafe-s0-part{i}' for i in range(8)]
    archive = original + ['c4-1202-navsafe-s0-report']
    if any((POOL/'claims'/k).exists() for k in archive):
        raise ValueError('A source task has already been claimed')
    cloud = json.loads((ROOT/'records/cloud-queued/STATE.json').read_bytes())
    if cloud['jobs'][0]['status'] != 'Queuing':
        raise ValueError('Recheck admission of the second node before scheduling')
    using_all = []
    for f in (POOL/'tasks').glob('c4-1202-*.json'):
        started = POOL/'claims'/f.stem/'STARTED.json'
        if (started.exists() and not (POOL/'results'/f.name).exists()
                and json.loads(f.read_bytes())['resources']['gpus'] == 16):
            using_all.append(f.stem)
    if not using_all or any(k in archive for k in using_all):
        raise ValueError('The assigned node must already be running a separate 16-card task')
    ARCHIVE.mkdir(exist_ok=True)
    changed = []
    def submit(name, args):
        if not (POOL/'tasks'/(name+'.json')).exists():
            subprocess.run([sys.executable,'-B',str(ROOT/'src/submit.py'),name,*args],cwd=ROOT,check=True)
        changed.append(name)
    for i in range(8):
        name = f'c4-1202-navsafe-s0-two-lane-{i}'
        priority = 3 if i < 2 else 4 if i < 6 else 8
        submit(name,['--gpus','16','--cpus','128','--mem','512','--priority',str(priority),'--no-idle-fill',
                     '--after','c4-1202-navsafe-double-16gate',*code,'--','{python}','-B',
                     'src/navsafe_team_concurrency.py','shard','--shard',str(i),'--cpus-per-lane','4'])
    after = [v for k in changed for v in ('--after',k)]
    submit('c4-1202-navsafe-s0-two-lane-report',['--gpus','0','--cpus','12','--mem','64',
           '--priority','1',*after,*code,'--','{python}','-B','src/navsafe_team_final.py','aggregate'])
    for name in reversed(archive):
        f = POOL/'tasks'/f'{name}.json'
        stored = ROOT/'records/tasks'/f.name
        if (POOL/'claims'/name).exists() or (POOL/'results'/f.name).exists():
            raise ValueError(f'Claimed source must be retained {name}')
        if f.exists():
            if digest(f) != digest(stored) or (ARCHIVE/f.name).exists():
                raise ValueError(f'Prior task differs from the recorded immutable spec {name}')
            os.rename(f,ARCHIVE/f.name)
        if digest(ARCHIVE/f.name) != digest(stored):
            raise ValueError('Archived task signature changed')
    result = dict(utc=datetime.now(timezone.utc).isoformat(), gate_sha256=digest(GATE),
                  original_unclaimed_specs={k:digest(ARCHIVE/(k+'.json')) for k in archive},
                  replacements=changed, continued_formal_root=str(FORMAL),freeze_sha256=digest(freeze),
                  throughput_speedup=gate['throughput_speedup'],other_active_16_card_task=using_all)
    (ARCHIVE/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
