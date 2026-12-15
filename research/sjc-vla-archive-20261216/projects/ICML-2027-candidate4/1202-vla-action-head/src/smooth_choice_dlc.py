"""Solve and independently replay a quarter of the fixed 2,048-scene panel."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from features_pack import sha


def main(group):
    if group not in range(4):
        raise ValueError('Choose one of the four registered job groups')
    out = Path('runtime/smooth-choice-full2048')
    solver = Path('src/smooth_choice_solve.py')
    verifier = Path('src/smooth_choice_verify.py')

    def part(index):
        meta = out / f'shard-{index:03d}.json'
        if meta.exists():
            receipt = json.loads(meta.read_bytes())
            if (receipt['source_sha256'] != sha(solver)
                    or receipt['proofs_sha256'] != sha(out/f'shard-{index:03d}.jsonl.gz')
                    or receipt['shard'] != index or receipt['shards'] != 16):
                raise ValueError('Existing shard has a different source or proof payload')
        else:
            subprocess.run([sys.executable, '-B', str(solver), '--root', str(out), '--panel-scenes',
                            '2048', '--shard', str(index), '--shards', '16', '--workers', '8'], check=True)
        if not (out/f'shard-{index:03d}-verified.json').exists():
            subprocess.run([sys.executable, '-B', str(verifier), 'verify', '--root', str(out),
                            '--shard', str(index)], check=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(part, range(4*group, 4*group+4)))


if __name__ == '__main__':
    main(int(sys.argv[1]))
