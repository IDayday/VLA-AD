"""Run eight already-defined blind shards within one 32-core CPU allocation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys


def main(mode):
    finite = mode == 'finite'
    if mode not in ('continuous', 'finite', 'reveal'):
        raise ValueError('Expected continuous, finite or reveal')
    roots = ['runtime/cross-menu-full256', 'runtime/cross-menu-finite2048']
    if mode == 'reveal':
        if not all((Path(root) / 'SEALED.json').is_file() for root in roots):
            raise ValueError('Both complete studies must seal all splits before either reveal')
        for root in roots:
            subprocess.run([sys.executable, '-B', 'src/cross_menu_audit.py', 'reveal', '--root', root], check=True)
        return
    root = roots[int(finite)]

    def run_shard(shard):
        extra = ['--finite-only'] if finite else []
        subprocess.run([sys.executable, '-B', 'src/cross_menu_solve.py', 'predict',
                        '--out', root, '--shard', str(shard), '--shards', '8', '--workers', '8', *extra], check=True)
        subprocess.run([sys.executable, '-B', 'src/cross_menu_audit.py', 'verify',
                        '--root', root, '--shard', str(shard), '--workers', '8'], check=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run_shard, range(8)))
    subprocess.run([sys.executable, '-B', 'src/cross_menu_audit.py', 'seal', '--root', root], check=True)


if __name__ == '__main__':
    main(sys.argv[1])
